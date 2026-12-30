from __future__ import annotations

import base64
import ctypes
import functools
import inspect
import math
import os
import platform
import re
import uuid
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, TypeVar, cast

import yaml

import gamspy._gdx as gdxio
import gamspy._symbols as syms
import gamspy._symbols.implicits as implicits
import gamspy._validation as validation
from gamspy._config import get_option
from gamspy._special_values import SpecialValues
from gamspy._universe import Universe, is_universe
from gamspy.exceptions import ValidationError

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from types import CodeType

    import pandas as pd

    from gamspy import Alias, Equation, Model, Set, UniverseAlias, Variable
    from gamspy._algebra.domain import Domain
    from gamspy._algebra.expression import Expression
    from gamspy._notation import Notation
    from gamspy._symbols.implicits import ImplicitParameter, ImplicitSet
    from gamspy._types import IndexType, SymbolType, ValidatedDomainType

_T = TypeVar("_T")

SPECIAL_VALUE_MAP = {
    SpecialValues.NA: "NA",
    SpecialValues.UNDEF: "UNDF",
    SpecialValues.POSINF: "INF",
    SpecialValues.NEGINF: "-INF",
}

CAPABILITIES_FILE = "gmscmpNT.txt" if platform.system() == "Windows" else "gmscmpun.txt"

user_dir = os.path.expanduser("~")
DEFAULT_DIR = os.path.join(user_dir, ".local", "share", "GAMSPy")
if platform.system() == "Darwin":
    DEFAULT_DIR = os.path.join(user_dir, "Library", "Application Support", "GAMSPy")
elif platform.system() == "Windows":
    DEFAULT_DIR = os.path.join(user_dir, "Documents", "GAMSPy")

_defaults: dict[str, dict[str, str]] = {}
_capabilities: dict[str, dict[str, list[str]]] = {}
_installed_solvers: dict[str, list[str]] = {}
_config_solvers: dict[str, dict[str, list[str]]] = {}
_personal_defaults: dict[str, dict[str, str]] = {}

_cached_system_directory = None


def getDefaultSolvers(
    system_directory: str, license_path: str | None = None
) -> dict[str, str]:
    """
    Returns the default solver for each problem type.

    Parameters
    ----------
    system_directory : str
    license_path : str | None, optional
        Path of the license file. A free personal license has its own default
        solvers, by default None.

    Returns
    -------
    dict[str, str]

    Examples
    --------
    >>> import gamspy as gp
    >>> import gamspy_base
    >>> default_solvers = gp.utils.getDefaultSolvers(gamspy_base.directory)

    """
    if license_path is not None and _is_free_personal_license(
        _read_license(license_path)
    ):
        return _get_personal_default_solvers(system_directory)

    global _defaults
    try:
        return _defaults[system_directory]
    except KeyError:
        ...

    capabilities_path = os.path.join(system_directory, CAPABILITIES_FILE)
    with open(capabilities_path, encoding="utf-8") as file:
        lines = file.read().split("DEFAULTS")[1].splitlines()[1:]

    defaults: dict[str, str] = {}
    for line in lines:
        problem, solver = line.split()
        defaults[problem] = solver

    # The capabilities file of gamspy_base has no default for RMPEC.
    defaults.setdefault("RMPEC", "NLPEC")

    _defaults[system_directory] = defaults
    return defaults


def _read_license(license_path: str) -> list[str]:
    with open(license_path, encoding="utf-8") as file:
        return file.readlines()


def _is_network_license(lines: list[str]) -> bool:
    return lines[0][54] == "+" and lines[4][47] == "N"


def _is_free_personal_license(lines: list[str]) -> bool:
    return len(lines) > 4 and "FREEPERSONAL" in lines[4]


def _get_personal_default_solvers(system_directory: str) -> dict[str, str]:
    """
    GAMS applies the commandLineParameters of gamsconfig_personal.yaml for a
    free personal license, which selects different default solvers.
    """
    global _personal_defaults
    try:
        return _personal_defaults[system_directory]
    except KeyError:
        ...

    defaults = dict(getDefaultSolvers(system_directory))
    config_path = os.path.join(system_directory, "gamsconfig_personal.yaml")
    try:
        with open(config_path, encoding="utf-8") as file:
            # the trailer after the end of the document is not YAML
            config = yaml.safe_load(file.read().split("\n...", 1)[0])
    except OSError:
        config = None
    except yaml.YAMLError as e:
        raise ValidationError(f"`{config_path}` is not a valid YAML file: {e}") from e

    if isinstance(config, dict):
        for entry in config.get("commandLineParameters") or []:
            for name, attributes in entry.items():
                if name.upper() in defaults:
                    defaults[name.upper()] = str(attributes["value"]).upper()

    _personal_defaults[system_directory] = defaults
    return defaults


def _get_capabilities_file_solvers(system_directory: str) -> dict[str, list[str]]:
    """
    Returns the solvers listed in the capabilities file mapped to the problem
    types they can solve.

    Parameters
    ----------
    system_directory : str

    Returns
    -------
    dict[str, list[str]]
    """
    capabilities_path = os.path.join(system_directory, CAPABILITIES_FILE)
    capabilities: dict[str, list[str]] = {}

    with open(capabilities_path, encoding="utf-8") as file:
        lines = file.read().splitlines()

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line or line.startswith("*"):
            index += 1
            continue
        if line == "DEFAULTS":
            break

        # e.g. `HIGHS 11 5 HI 1 0 2 LP MIP RMIP`, followed by `num_lines` + 1 lines
        solver, _, _, _, _, _, num_lines, *problem_types = line.split()
        capabilities[solver] = problem_types
        index += int(num_lines) + 2

    return capabilities


def _parse_solver_config(text: str) -> dict[str, list[str]]:
    # What follows the end of the YAML document (`...`) is not YAML.
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if re.match(r"\.\.\.([ \t]|$)", line):
            text = "\n".join(lines[:index])
            break

    config = yaml.safe_load(text)
    if not isinstance(config, dict):
        return {}

    solvers: dict[str, list[str]] = {}
    for entry in config.get("solverConfig") or []:
        if not isinstance(entry, dict):
            continue

        for name, attributes in entry.items():
            model_types = []
            if isinstance(attributes, dict):
                model_types = attributes.get("modelTypes") or []

            solvers[str(name).upper()] = [str(t).upper() for t in model_types]

    return solvers


def _get_config_solvers(system_directory: str) -> dict[str, list[str]]:
    """The solvers that are registered through gamsconfig.yaml"""
    global _config_solvers
    try:
        return _config_solvers[system_directory]
    except KeyError:
        ...

    solvers: dict[str, list[str]] = {}
    config_path = os.path.join(system_directory, "gamsconfig.yaml")
    try:
        with open(config_path, encoding="utf-8") as file:
            solvers = _parse_solver_config(file.read())
    except OSError:
        ...
    except yaml.YAMLError as e:
        raise ValidationError(f"`{config_path}` is not a valid YAML file: {e}") from e

    _config_solvers[system_directory] = solvers
    return solvers


def getSolverCapabilities(system_directory: str) -> dict[str, list[str]]:
    """
    Returns a dictionary where keys are the solvers and values are the
    capabilities of the solver.

    Parameters
    ----------
    system_directory : str

    Returns
    -------
    dict[str, list[str]]

    Examples
    --------
    >>> import gamspy.utils as utils
    >>> import gamspy_base
    >>> caps = utils.getSolverCapabilities(gamspy_base.directory)
    >>> # caps["CPLEX"] would return list like ['LP', 'MIP', ...]

    """
    global _capabilities
    try:
        return _capabilities[system_directory]
    except KeyError:
        ...

    capabilities = _get_capabilities_file_solvers(system_directory)
    capabilities.update(_get_config_solvers(system_directory))
    capabilities.pop("MPSGE", None)
    _capabilities[system_directory] = capabilities
    return capabilities


def getInstalledSolvers(system_directory: str) -> list[str]:
    """
    Returns the list of installed solvers

    Returns
    -------
    list[str]

    Raises
    ------
    ModuleNotFoundError
        In case gamspy_base is not installed.

    Examples
    --------
    >>> import gamspy_base
    >>> import gamspy.utils as utils
    >>> installed_solvers = utils.getInstalledSolvers(gamspy_base.directory)

    """
    global _installed_solvers
    try:
        return _installed_solvers[system_directory]
    except KeyError:
        ...

    solvers = [
        solver
        for solver in _get_capabilities_file_solvers(system_directory)
        if solver not in ("GUSS", "CONOPT")
    ]
    solvers.extend(
        solver
        for solver in _get_config_solvers(system_directory)
        if solver not in solvers
    )
    solvers.sort()
    _installed_solvers[system_directory] = solvers
    return solvers


def getAvailableSolvers() -> list[str]:
    """
    Returns all available solvers.

    Returns
    -------
    list[str]

    Raises
    ------
    ModuleNotFoundError
        In case gamspy_base is not installed.

    Examples
    --------
    >>> import gamspy.utils as utils
    >>> available_solvers = utils.getAvailableSolvers()

    """
    try:
        import gamspy_base
    except ModuleNotFoundError as e:  # pragma: no cover
        e.msg = "You must first install gamspy_base to use this functionality"
        raise e

    solvers = sorted(gamspy_base.available_solvers)
    if "CONOPT" in solvers and "CONOPT4" in solvers:
        solvers.remove("CONOPT")

    # cuOpt is not shipped as a gamspy-<solver_name> package but is installed from a
    # release archive. It is only available on Linux.
    if platform.system() == "Linux" and "CUOPT" not in solvers:
        solvers.append("CUOPT")
        solvers.sort()

    return solvers


def getInstallableSolvers() -> list[str]:
    """
    Returns all installable solvers.

    Returns
    -------
    list[str]

    Raises
    ------
    ModuleNotFoundError
        In case gamspy_base is not installed.

    Examples
    --------
    >>> import gamspy_base
    >>> import gamspy.utils as utils
    >>> available_solvers = utils.getInstallableSolvers()

    """
    try:
        import gamspy_base
    except ModuleNotFoundError as e:  # pragma: no cover
        e.msg = "You must first install gamspy_base to use this functionality"
        raise e

    return sorted(set(getAvailableSolvers()) - set(gamspy_base.default_solvers))


def checkAllSame(
    iterable1: Sequence[SymbolType], iterable2: Sequence[SymbolType]
) -> bool:
    """
    Checks if all elements of a sequence are equal to the all
    elements of another sequence.

    Parameters
    ----------
    iterable1 : Sequence of Symbols
    iterable2 : Sequence of Symbols

    Returns
    -------
    bool

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i")
    >>> j = gp.Set(m, "j")
    >>> k = gp.Set(m, "k")
    >>> list1 = [i, j]
    >>> list2 = [i, j]
    >>> gp.utils.checkAllSame(list1, list2)
    True
    >>> list3 = [i, j, k]
    >>> gp.utils.checkAllSame(list1, list3)
    False

    """
    if len(iterable1) != len(iterable2):
        return False

    all_same = True
    for elem1, elem2 in zip(iterable1, iterable2, strict=True):
        if elem1 is not elem2:
            return False
    return all_same


def isin(
    symbol: SymbolType | ImplicitParameter | ImplicitSet, sequence: Sequence
) -> bool:
    """
    Checks whether the given symbol in the sequence.
    Needed for symbol comparison since __eq__ magic
    is overloaded by the symbols.

    Parameters
    ----------
    symbol : Symbol
        Symbol to check
    sequence : Sequence
        Sequence that holds a sequence of symbols

    Returns
    -------
    bool

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i")
    >>> j = gp.Set(m, "j")
    >>> k = gp.Set(m, "k")
    >>> sets = [i, j]
    >>> gp.utils.isin(i, sets)
    True
    >>> gp.utils.isin(k, sets)
    False

    """
    return any(symbol is item for item in sequence)


def setBaseEqual(set_a: Set | Alias, set_b: Set | Alias) -> bool:
    """
    Checks if two sets are equal considering aliases as equal as well.

    Parameters
    ----------
    set_a : Set | Alias
    set_b : Set | Alias

    Returns
    -------
    bool

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i")
    >>> j = gp.Set(m, "j")
    >>> gp.utils.setBaseEqual(i, j)
    False
    >>> k = gp.Alias(m, "k", i)
    >>> gp.utils.setBaseEqual(k, i)
    True

    """
    a = getattr(set_a, "alias_with", set_a)
    b = getattr(set_b, "alias_with", set_b)
    return a == b


def _get_unique_name(prefix: str | None = None) -> str:
    """
    N= 2^122 and the collision probability is: 1 - e^(-(n^2 / 2*N))
    """
    u = uuid.uuid4()
    b64 = base64.urlsafe_b64encode(u.bytes)
    name = b64.rstrip(b"=").decode("ascii").replace("-", "_")
    return name if prefix is None else f"{prefix}_{name}"


@functools.cache
def _declaration_plumbing() -> tuple[frozenset[int], tuple[CodeType, ...]]:
    """Ids of every function that sits between a declaration and _get_name_from_stack."""
    import gamspy as gp
    from gamspy._model import ModelConstructor
    from gamspy._symbols.base import BaseSymbol, SymbolConstructor

    plumbing = {
        _get_name_from_stack.__code__,
        gp.Container._get_symbol_name.__code__,
        SymbolConstructor.__call__.__code__,
        ModelConstructor.__call__.__code__,
        BaseSymbol._resolve_container_and_name.__code__,
        gp.Model.__init__.__code__,
        gp.MultiObjectiveModel.__init__.__code__,
    }
    plumbing.update(
        cls.__init__.__code__
        for cls in (
            gp.Set,
            gp.Parameter,
            gp.Variable,
            gp.Equation,
            gp.Alias,
            gp.UniverseAlias,
        )
    )
    plumbing.update(
        getattr(gp.Container, attribute).__code__
        for attribute in dir(gp.Container)
        if attribute.startswith("add")
    )

    codes = tuple(plumbing)

    return frozenset(map(id, codes)), codes


def _get_name_from_stack() -> str:
    try:
        frame = inspect.currentframe()
        if frame is None:
            raise RuntimeError("Could not get current frame")

        # Walk out of the declaration plumbing to the frame that declared the symbol.
        plumbing, _pinned = _declaration_plumbing()
        while frame is not None and id(frame.f_code) in plumbing:
            frame = frame.f_back

        if frame is None:
            raise RuntimeError("Call stack is not deep enough")

        info = inspect.getframeinfo(frame)

        if not info.code_context:
            raise RuntimeError("No code context available")

        line = info.code_context[0]

        # Pretty naive but this is the best chance we've got with little overhead.
        # e.g. "i = Set(m)" -> "i"
        name = line.split("=", maxsplit=1)[0].strip()

        return validation.validate_name(name)
    except Exception as e:
        raise ValidationError(
            f"It is not possible to get the Python variable name in this context: {e}"
        ) from e


def _calculate_infeasibilities(symbol: Variable | Equation) -> pd.DataFrame:
    records = symbol.records
    if records is None:
        raise ValidationError(
            "The model is not solved yet. Please solve the model first to compute the infeasibilities."
        )

    infeas_rows = records.where(
        (records["level"] < records["lower"]) | (records["level"] > records["upper"])
    ).dropna()
    lower_distance = (infeas_rows["lower"] - infeas_rows["level"]).abs()
    upper_distance = (infeas_rows["upper"] - infeas_rows["level"]).abs()
    infeas = lower_distance.combine(upper_distance, min)
    infeas_rows["infeasibility"] = infeas

    return infeas_rows


def _filter_gams_string(raw_string: str) -> str:
    FILTERS = (
        "$onMultiR",
        "$offMulti",
        "$onUNDF",
        "$offUNDF",
        "$onDotL",
        "$offDotL",
        "$gdxIn",
        "$loadDC",
        "$offUNDF",
        "execute_unload",
        "Parameter autogen",
        "autogen",
        "$offListing",
        "$onListing",
    )
    filtered_lines = [
        line for line in raw_string.split("\n") if not line.startswith(FILTERS)
    ]
    return "\n".join(filtered_lines)


def _get_license_path(system_directory: str) -> str:
    license_path = get_option("LICENSE_PATH")
    if license_path:
        if not os.path.isfile(license_path):
            raise ValidationError(
                f"`{license_path}` given by the `LICENSE_PATH` option is not a valid license path."
            )

        return license_path

    # Check if a new license was installed.
    gamspy_license_path = os.path.join(DEFAULT_DIR, "gamspy_license.txt")
    if os.path.exists(gamspy_license_path):
        return gamspy_license_path

    # No preinstalled licenses on the machine. Use the demo license.
    return os.path.join(system_directory, "gamslice.txt")


def _get_license_expiration_date(lines: list[str]) -> tuple[date, bool]:
    month = lines[3][0:2]
    m = month[1] if month[0] == "0" else month[0]
    mval = 0
    if "1" <= m <= "9":
        mval = ord(m) - ord("0")
    elif "A" <= m <= "Z":
        mval = ord(m) - ord("A") + 10
    elif "a" <= m <= "z":
        mval = ord(m) - ord("a") + 36

    assert mval > 0
    is_time_limited = month[0] == "0"
    # GAMS counts a month as 30 days and keeps a time-limited license working
    # for 30 days after its evaluation period
    expiration = datetime.strptime(lines[0][48:54], "%y%m%d") + timedelta(
        days=(mval + 1) * 30
    )
    return expiration.date(), is_time_limited


def _check_license_expiration(license_path: str, lines: list[str]) -> None:
    if not lines[3].startswith("0"):
        return

    expiration, _ = _get_license_expiration_date(lines)
    if date.today() > expiration:
        raise ValidationError(
            f"The GAMSPy license at `{license_path}` expired on {expiration}. "
            "Run `gamspy install license <access code or path>` to install a valid license."
        )


def _quote_path(path: str | os.PathLike[str]) -> str:
    return f'"{os.path.abspath(path)}"'


def _to_list(obj: IndexType) -> list:
    """Converts the given object to a list"""
    if type(obj) is tuple:
        return list(obj)

    if type(obj) is not list:
        return [obj]

    return obj


def _map_special_values(value: float) -> float | str:
    # A finite nonzero float is never special: EPS is -0.0, NA and UNDEF are NaN.
    if value and math.isfinite(value):
        return value

    if not get_option("MAP_SPECIAL_VALUES"):
        return value

    if SpecialValues.isEps(value):
        return "EPS"

    if SpecialValues.isNA(value):
        return SPECIAL_VALUE_MAP[SpecialValues.NA]

    if SpecialValues.isUndef(value):
        return SPECIAL_VALUE_MAP[SpecialValues.UNDEF]

    if value in SPECIAL_VALUE_MAP:
        return SPECIAL_VALUE_MAP[value]

    return value


_DOMAIN_ELEMENT_TYPES: tuple[type, ...] = ()


def _get_domain_element_types() -> tuple[type, ...]:
    """
    Types that can occupy a position of a domain and know how to represent
    themselves in GAMS and in mathematical notation.
    """
    global _DOMAIN_ELEMENT_TYPES
    if not _DOMAIN_ELEMENT_TYPES:
        from gamspy._algebra.expression import ShiftExpression

        _DOMAIN_ELEMENT_TYPES = (
            syms.Set,
            syms.Alias,
            syms.UniverseAlias,
            implicits.ImplicitSet,
            ShiftExpression,
        )

    return _DOMAIN_ELEMENT_TYPES


def _get_domain_str(
    domain: Iterable[Set | Alias | UniverseAlias | ImplicitSet | Universe | str],
    *,
    notation: Notation | None = None,
) -> str:
    """
    Creates the string format of a given domain

    Parameters
    ----------
    domain : Set | Alias | ImplicitSet | str
    notation : Notation, optional
        Mathematical notation of the domain. The domain is represented in GAMS if
        it is not given.

    Returns
    -------
    str

    Raises
    ------
    Exception
        Given domain must contain only sets, aliases or strings
    """
    domain_strs = []
    for elem in domain:
        if isinstance(elem, str):
            # A relaxed domain label is quoted, the universe label is not.
            if is_universe(elem):
                domain_strs.append(elem)
            elif notation is not None:
                domain_strs.append(notation.label(elem))
            else:
                domain_strs.append('"' + elem + '"')
        elif isinstance(elem, (Universe, *_get_domain_element_types())):
            if notation is not None:
                domain_strs.append(elem._math_repr(notation))
            else:
                domain_strs.append(elem.gamsRepr())
        else:
            raise ValidationError(
                f"Domain type must be str, Set or Alias but found {type(elem)}"
            )

    return "(" + ",".join(domain_strs) + ")"


def _permute_domain(domain: Sequence[_T], dims: Sequence[int]) -> list[_T]:
    """
    Returns a new array where original domain's dimensions are permuted.

    Parameters
    ----------
    domain : list[Set | str]
    dims : list[int]

    Returns
    -------
    list[Set | str]

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i")
    >>> j = gp.Set(m, "j")
    >>> k = gp.Set(m, "k")
    >>> domain = [i, j, k]
    >>> new_domain = gp.utils._permute_domain(domain, [2, 0, 1])
    >>> new_domain[0] is domain[2]
    True
    >>> new_domain[1] is domain[0]
    True
    >>> new_domain[2] is domain[1]
    True

    """
    new_domain = [domain[dim] for dim in dims]
    return new_domain


def _invert_permutation(dims: list[int]) -> list[int]:
    """
    Returns the inverse of a permutation given as a list of integers.
    """
    inverse = [0] * len(dims)
    for position, dim in enumerate(dims):
        inverse[dim] = position

    return inverse


def _get_set(
    domain: Sequence[Set | Alias | ImplicitSet | Domain | Expression],
) -> list:
    from gamspy import Domain
    from gamspy._algebra.expression import ShiftExpression

    res = []
    for el in domain:
        if isinstance(el, ShiftExpression):
            # A lag/lead is a domain element on its own, unpacking it to its
            # left operand would drop the shift.
            res.append(el)
        elif hasattr(el, "left"):
            if hasattr(el.left, "sets"):
                res.extend(el.left.sets)  # ty: ignore[invalid-argument-type]
            else:
                res.append(el.left)
        elif isinstance(el, Domain):
            res.extend(el.sets)
        else:
            res.append(el)

    return res


def _unpack(domain: ValidatedDomainType) -> list:
    """Flatten a domain into the sets it puts under control."""
    from gamspy._algebra.expression import ShiftExpression

    unpacked = []
    for elem in domain:
        if isinstance(elem, ShiftExpression):
            # A lag/lead operation carries no domain of its own; the shifted
            # set itself is the controlled index.
            unpacked.append(elem.parent)
        elif isinstance(elem, implicits.ImplicitSet):
            unpacked.extend(_unpack(elem.domain))
            unpacked.append(elem.parent)
        else:
            unpacked.append(elem)

    return unpacked


def _parse_generated_equations(model: Model, listing_file: str) -> None:
    with open(listing_file) as file:
        lines = file.readlines()
        lines = [line.strip() for line in lines]
        lines = [line for line in lines if line not in ("\n", "")]

    equation_listing_start_idx = 0
    for idx, line in enumerate(lines):
        if line.startswith("Equation Listing"):
            equation_listing_start_idx = idx
            break

    lines = lines[equation_listing_start_idx + 1 :]

    equation_listing_end_idx = 0
    for idx, line in enumerate(lines):
        if line.startswith(
            "G e n e r a l   A l g e b r a i c   M o d e l i n g   S y s t e m"
        ):
            equation_listing_end_idx = idx
            break

    lines = lines[: equation_listing_end_idx - 1]

    idx = 0
    for equation in model.equations:
        while not lines[idx].startswith(f"---- {equation.name}"):
            idx += 1

        idx += 1
        equation_listing: list[str] = []

        while idx < len(lines) and lines[idx].startswith(equation.name):
            equation_listing.append(lines[idx])
            idx += 1

        equation._equation_listing = equation_listing


def _parse_generated_variables(model: Model, listing_file: str) -> None:
    from gams.core.gdx import GMS_DT_VAR

    variable_names = gdxio._get_symbol_names_from_gdx(
        model.container.system_directory,
        model.container._gdx_out,
        symbol_type=GMS_DT_VAR,
    )
    model._variable_names = variable_names

    with open(listing_file) as file:
        lines = file.readlines()

    variable_listing_start_idx = 0
    for idx, line in enumerate(lines):
        if line.startswith("Column Listing"):
            variable_listing_start_idx = idx
            break

    variable_listing_start_idx += 3

    lines = lines[variable_listing_start_idx:]

    variable_listing_end_idx = 0
    for idx, line in enumerate(lines):
        if line.startswith(
            "G e n e r a l   A l g e b r a i c   M o d e l i n g   S y s t e m"
        ):
            variable_listing_end_idx = idx
            break

    lines = lines[: variable_listing_end_idx - 1]

    for name in variable_names:
        listings: list[str] = []
        idx = 0
        while idx < len(lines) and not lines[idx].startswith(f"---- {name}"):
            idx += 1

        idx += 2
        start_index = idx
        while idx < len(lines):
            line = lines[idx]
            if line.startswith("----"):
                listings = listings[:-1]
                break

            if line == "\n":
                listings.append("".join(lines[start_index:idx]))
                start_index = idx + 1

            idx += 1

        variable = cast("Variable", model.container._data[name])
        variable._column_listing = listings

    return None


def _return_freed_memory_to_os() -> None:
    if platform.system() != "Linux":
        return

    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # pragma: no cover
        ...
