from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from typing import TYPE_CHECKING, cast

from gamspy import Container
from gamspy._internals import MODEL_ATTRIBUTE_MAP
from gamspy.exceptions import ValidationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gamspy._symbols import Equation, Variable


def serialize(container: Container, path: str) -> None:
    """
    Serializes the given Container into a zip file.

    Parameters
    ----------
    container : Container
        Container to be serialized.
    path : str
        Path to the zip file.

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=range(3))
    >>> gp.serialize(m, "serialization_path.zip")

    """
    if not path.endswith(".zip"):
        raise ValidationError(f"The path must end with .zip but found {path}")

    if not isinstance(container, Container):
        raise ValidationError(
            f"`container` must be of type Container but found {type(container)}"
        )

    with tempfile.TemporaryDirectory() as tmpdir_name:
        g00_path = os.path.join(tmpdir_name, "gams_state.g00")
        json_path = os.path.join(tmpdir_name, "dict.json")

        # Dump the GAMS State to disc
        with container._options._temporary_extra_options({"save": g00_path}):
            container._synch_with_gams()

        # Serialize symbols
        info = {}
        for name, symbol in container._data.items():
            info[name] = symbol._serialize()

        # Serialize models
        models = {}
        for model in container.models.values():
            models[model.name] = model._serialize()

        info["models"] = models

        with open(json_path, "w") as file:
            json.dump(info, file)

        shutil.make_archive(path[:-4], "zip", tmpdir_name)


def deserialize(path: str) -> Container:
    """
    Deserializes the given zip file into a Container.

    Parameters
    ----------
    path : str
        Path to the zip file.

    Returns
    -------
    Container
        Deserialized Container.

    Raises
    ------
    ValidationError
        In case the given path is not a zip file.

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=["i1"])
    >>> m.serialize("model.zip")
    >>> m2 = gp.deserialize("model.zip")
    >>> print(m2["i"].toList())
    ['i1']

    """
    if not zipfile.is_zipfile(path):
        raise ValidationError(f"`{path}` is not a zip file.")

    src = path
    dst = path[:-4]
    shutil.unpack_archive(src, dst, "zip")
    g00_path = os.path.join(dst, "gams_state.g00")
    json_path = os.path.join(dst, "dict.json")

    with open(json_path) as file:
        info = json.load(file)

    container = Container(load_from=g00_path)

    # Deserialize symbols
    for name, symbol in container._data.items():
        if name in info:
            symbol._deserialize(info[name])

    # Deserialize models
    models = info["models"]
    for name, model in models.items():
        objective_variable = cast("str | None", model.get("_objective_variable", None))
        equation_names = model["equations"]
        if model["sense"] == "FEASIBILITY" and objective_variable is not None:
            # The model generates its objective variable and equation again on
            # construction, so the serialized ones must not be passed in.
            objective_variable = None
            equation_names = [
                equation_name
                for equation_name in equation_names
                if equation_name != f"{name}_objective"
            ]

        equations = [
            equation
            for equation in container.getEquations()
            if equation.name in equation_names
        ]

        deserialized_matches: dict[str, str | Sequence[str]] = model.get(
            "_matches", None
        )
        matches: dict[Equation | Sequence[Equation], Variable | Sequence[Variable]] = {}
        if deserialized_matches is not None:
            for key, value in deserialized_matches.items():
                if isinstance(value, str):
                    matches[container[key]] = container[value]  # ty: ignore[invalid-assignment]
                else:
                    matches[container[key]] = [  # ty: ignore[invalid-assignment]
                        container[var_name] for var_name in value
                    ]

        if objective_variable is not None:
            objective_variable = cast("Variable", container[objective_variable])

        deserialized_model = container.addModel(
            name=name,
            problem=model["problem"],
            sense=model["sense"],
            equations=equations,
            matches=matches,
            objective=objective_variable,
        )
        for attribute in MODEL_ATTRIBUTE_MAP.values():
            setattr(deserialized_model, attribute, model[attribute])

    return container
