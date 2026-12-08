from __future__ import annotations

import contextlib
import os
import warnings
from difflib import get_close_matches
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast, get_args, overload

import pydantic
from pydantic import BaseModel, BeforeValidator, ConfigDict

from gamspy.exceptions import ValidationError

if TYPE_CHECKING:
    from collections.abc import Generator

OptionName = Literal[
    "GAMS_SYSDIR",
    "LICENSE_PATH",
    "VALIDATION",
    "DOMAIN_VALIDATION",
    "SOLVER_VALIDATION",
    "SOLVER_OPTION_VALIDATION",
    "MAP_SPECIAL_VALUES",
    "ASSUME_VARIABLE_SUFFIX",
    "USE_PY_VAR_NAME",
    "DROP_DOMAIN_VIOLATIONS",
    "ALLOW_AMBIGUOUS_EQUATIONS",
    "STRICT_POWER_OPERATOR",
]

OPTION_NAMES: tuple[str, ...] = get_args(OptionName)

configuration: dict[str, Any] = {}

_DROP_DOMAIN_VIOLATIONS_DEPRECATION = (
    "`DROP_DOMAIN_VIOLATIONS` option is deprecated and will be removed in a"
    " future release. Use the `drop_domain_violations` argument of"
    " `setRecords` or the symbol constructors instead."
)


def _unknown_option_message(name: str) -> str:
    message = f"`{name}` is not a valid GAMSPy option."
    matches = get_close_matches(word=name, possibilities=OPTION_NAMES, n=1)
    if matches:
        message += f" Did you mean `{matches[0]}`?"

    return f"{message} Valid options are: {', '.join(OPTION_NAMES)}."


def _int_from_str(value: object) -> object:
    if isinstance(value, str):
        with contextlib.suppress(ValueError):
            return int(value)

    return value


def _lowercase(value: object) -> object:
    return value.lower() if isinstance(value, str) else value


def _fspath(value: object) -> object:
    return os.fspath(value) if isinstance(value, os.PathLike) else value


_Flag = Annotated[Literal[0, 1], BeforeValidator(_int_from_str)]
_Path = Annotated[str, BeforeValidator(_fspath)]


class _Options(BaseModel):
    """Types, allowed values and defaults of the options."""

    model_config = ConfigDict(extra="forbid")

    # Set to the gamspy_base directory by _set_default_options.
    GAMS_SYSDIR: _Path = ""
    # No license path by default. GAMSPy discovers the license in this case.
    LICENSE_PATH: _Path = ""
    # Enable all validations by default
    VALIDATION: _Flag = 1
    DOMAIN_VALIDATION: _Flag = 1
    SOLVER_VALIDATION: _Flag = 1
    SOLVER_OPTION_VALIDATION: _Flag = 1
    MAP_SPECIAL_VALUES: _Flag = 1
    # Assume .l (1) or .scale (2) for variables in assignments
    ASSUME_VARIABLE_SUFFIX: Annotated[
        Literal[0, 1, 2], BeforeValidator(_int_from_str)
    ] = 1
    # Try to use the Python variable name in case the name is not provided.
    USE_PY_VAR_NAME: Literal["no", "yes", "yes-or-autogenerate"] = "yes-or-autogenerate"
    # Do not drop the domain violations by default
    DROP_DOMAIN_VIOLATIONS: _Flag = 0
    # Do not allow ambiguity in MCP, EMP, MPEC models by default
    ALLOW_AMBIGUOUS_EQUATIONS: Annotated[
        Literal["auto", "no", "yes"], BeforeValidator(_lowercase)
    ] = "auto"
    # Map ** to power/sqrt instead of GAMS' rPower where possible by default.
    STRICT_POWER_OPERATOR: _Flag = 0


def _validate(values: dict[str, object], *, from_environment: bool) -> _Options:
    try:
        return _Options.model_validate(values)
    except pydantic.ValidationError as e:
        problems = []
        for error in e.errors():
            name = str(error["loc"][0])
            if from_environment:
                name = f"GAMSPY_{name}"

            problems.append(
                f"Invalid value {error['input']!r} for `{name}`: {error['msg']}."
            )

        raise ValidationError("\n".join(problems)) from None


def _set_default_options() -> None:
    values: dict[str, object] = {}
    try:
        import gamspy_base

        values["GAMS_SYSDIR"] = gamspy_base.directory
    except ModuleNotFoundError:
        ...

    for name in OPTION_NAMES:
        value = os.getenv(f"GAMSPY_{name}")
        if value is not None:
            values[name] = value

    if "GAMSPY_DROP_DOMAIN_VIOLATIONS" in os.environ:
        warnings.warn(
            _DROP_DOMAIN_VIOLATIONS_DEPRECATION,
            category=DeprecationWarning,
            stacklevel=3,
        )

    options = _validate(values, from_environment=True)
    exclude = set() if "GAMS_SYSDIR" in values else {"GAMS_SYSDIR"}
    configuration.update(options.model_dump(exclude=exclude))


def set_options(options: dict[OptionName, Any]) -> None:
    """
    Sets the given configuration options.

    See https://gamspy.readthedocs.io/en/latest/user/advanced/configuration.html
    for the available options.

    Parameters
    ----------
    options : dict[str, Any]
        Option names mapped to their new values.

    Raises
    ------
    ValidationError
        In case the given options are not in dict type, in case an
        option name is not recognized or in case a value is not allowed
        for its option.

    Examples
    --------
    >>> import gamspy as gp
    >>> gp.set_options({"DOMAIN_VALIDATION": 1})

    """
    if not isinstance(options, dict):
        raise ValidationError(
            f"`options` must be a dictionary but found: `{type(options)}`"
        )

    given = cast("dict[str, Any]", options)

    # Validate all up front to avoid partially updated config.
    for name in given:
        if name not in OPTION_NAMES:
            raise ValidationError(_unknown_option_message(name))

    if "DROP_DOMAIN_VIOLATIONS" in given:
        warnings.warn(
            _DROP_DOMAIN_VIOLATIONS_DEPRECATION,
            category=DeprecationWarning,
            stacklevel=2,
        )

    validated = _validate(given, from_environment=False)
    configuration.update(validated.model_dump(include=set(given)))


@contextlib.contextmanager
def _temporary_options(options: dict[OptionName, Any]) -> Generator[None]:
    previous: dict[str, Any] = {
        name: configuration[name] for name in options if name in configuration
    }
    set_options(options)
    try:
        yield
    finally:
        for name in options:
            configuration.pop(name, None)

        configuration.update(previous)


@overload
def get_option(
    name: Literal[
        "GAMS_SYSDIR",
        "LICENSE_PATH",
        "USE_PY_VAR_NAME",
        "ALLOW_AMBIGUOUS_EQUATIONS",
    ],
) -> str: ...
@overload
def get_option(
    name: Literal[
        "VALIDATION",
        "DOMAIN_VALIDATION",
        "SOLVER_VALIDATION",
        "SOLVER_OPTION_VALIDATION",
        "MAP_SPECIAL_VALUES",
        "ASSUME_VARIABLE_SUFFIX",
        "DROP_DOMAIN_VIOLATIONS",
        "STRICT_POWER_OPERATOR",
    ],
) -> int: ...
@overload
def get_option(name: str) -> str | int: ...
def get_option(name: str) -> str | int:
    """
    Returns the requested option.

    See https://gamspy.readthedocs.io/en/latest/user/advanced/configuration.html
    for the available options.

    Parameters
    ----------
    name : str
        Option name.

    Returns
    -------
    str | int
        The value of the option.

    Raises
    ------
    KeyError
        In case the option is not set.

    Examples
    --------
    >>> import gamspy as gp
    >>> gp.set_options({"DOMAIN_VALIDATION": 0})
    >>> gp.get_option("DOMAIN_VALIDATION")
    0
    >>> gp.set_options({"DOMAIN_VALIDATION": 1})

    """
    try:
        return configuration[name]
    except KeyError as e:
        raise KeyError(_unknown_option_message(name)) from e
