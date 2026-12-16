from __future__ import annotations

import os
import re
import sys
import threading
import warnings
from collections.abc import Iterable, Sequence
from enum import IntEnum
from types import EllipsisType
from typing import TYPE_CHECKING, Literal, TextIO, cast

from gams.core.opt import (
    GMS_SSSIZE,
    new_optHandle_tp,
    optClearMessages,
    optCreateD,
    optFree,
    optGetMessage,
    optMessageCount,
    optReadDefinition,
    optReadParameterFile,
    optResetAll,
)

import gamspy._algebra.expression as expression
import gamspy._symbols as symbols
import gamspy._symbols.implicits as implicits
import gamspy.utils as utils
from gamspy._config import get_option
from gamspy._internals import GAMS_SYMBOL_MAX_LENGTH
from gamspy._model import Problem, Sense
from gamspy._options import (
    CONTAINER_FORBIDDEN_OPTIONS,
    EXECUTION_OPTIONS,
    Options,
)
from gamspy._universe import Universe, is_universe, is_universe_domain
from gamspy.exceptions import ValidationError

if TYPE_CHECKING:
    from gamspy import (
        Alias,
        Equation,
        Expression,
        Model,
        Parameter,
        Set,
        UniverseAlias,
        Variable,
    )
    from gamspy._algebra.operation import Operation
    from gamspy._symbols.implicits import (
        ImplicitParameter,
        ImplicitSet,
        ImplicitVariable,
    )
    from gamspy._types import IndexType, ValidatedIndexType

NAME_MATCH_REGEX = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,62}$")

RESERVED_WORDS = (
    "abort",
    "acronym",
    "acronyms",
    "alias",
    "all",
    "and",
    "binary",
    "break",
    "card",
    "continue",
    "diag",
    "display",
    "do",
    "else",
    "elseif",
    "endfor",
    "endif",
    "endloop",
    "endwhile",
    "eps",
    "equation",
    "equations",
    "execute",
    "execute_load",
    "execute_loaddc",
    "execute_loadhandle",
    "execute_loadpoint",
    "execute_unload",
    "execute_unloaddi",
    "execute_unloadidx",
    "file",
    "files",
    "for",
    "free",
    "function",
    "functions",
    "if",
    "inf",
    "integer",
    "logic",
    "loop",
    "model",
    "models",
    "na",
    "negative",
    "nonnegative",
    "no",
    "not",
    "option",
    "options",
    "or",
    "ord",
    "parameter",
    "parameters",
    "positive",
    "prod",
    "put",
    "put_utility",
    "putclear",
    "putclose",
    "putfmcl",
    "puthd",
    "putheader",
    "putpage",
    "puttitle",
    "puttl",
    "repeat",
    "sameas",
    "sand",
    "scalar",
    "scalars",
    "semicont",
    "semiint",
    "set",
    "sets",
    "singleton",
    "smax",
    "smin",
    "solve",
    "sor",
    "sos1",
    "sos2",
    "sum",
    "system",
    "table",
    "tables",
    "then",
    "undf",
    "until",
    "variable",
    "variables",
    "while",
    "xor",
    "yes",
)


def get_dimension(
    domain: Sequence[Set | Alias | ImplicitSet | str],
) -> int:
    dimension = 0

    for elem in domain:
        if isinstance(elem, (symbols.Set, symbols.Alias)):
            dimension += elem.dimension
        elif isinstance(elem, (implicits.ImplicitSet, expression.ShiftExpression)):
            dimension += elem.parent.dimension
        else:
            if hasattr(elem, "dimension"):
                dimension += elem.dimension  # ty: ignore[unsupported-operator]
            else:
                dimension += 1

    return dimension


def get_domain_path(symbol: Set | Alias | ImplicitSet) -> list[str]:
    path: list[str] = []
    # Walks through: a set-like symbol, the universe, or a relaxed domain label.
    # The latter two terminates the walk.
    elem = symbol

    while not is_universe(elem):
        if isinstance(elem, str):
            # A relaxed domain label terminates the path.
            path.insert(0, elem)
            break

        path.insert(0, elem.name)

        if type(elem) is symbols.Alias:
            path.insert(0, elem.alias_with.name)

        if hasattr(elem, "domain"):
            parent = elem.domain[0]
        else:
            break

        # i(i) case
        if not isinstance(parent, str) and parent.name == elem.name:
            break

        elem = parent

    return path


def validate_dimension(
    symbol: Set
    | Alias
    | Parameter
    | Variable
    | Equation
    | ImplicitSet
    | ImplicitParameter
    | ImplicitVariable
    | Operation
    | Expression,
    given_indices: Sequence[Set | Alias | ImplicitSet | str],
) -> None:
    dimension = get_dimension(given_indices)

    if dimension != symbol.dimension:
        raise ValidationError(
            f"The `{symbol.gamsRepr()}` is referenced with"
            f" {'more' if dimension > symbol.dimension else 'less'} indices"
            f" than declared. Declared dimension is {symbol.dimension} but"
            f" given dimension is {dimension}"
        )


def _expand_leaf(
    leaf: Set | Alias | ImplicitSet | str,
) -> list[Set | Alias | None]:
    """
    Flattens a single domain element into the components it spans.
    For example, R_UC[r, UC_N] used inside R_UCT[R_UC[r, UC_N], t] occupies
    two positions. Expanding it keeps subsequent positions aligned.
    """
    if isinstance(leaf, (implicits.ImplicitSet, expression.ShiftExpression)):
        return cast("list[Set | Alias | None]", _index_components(leaf))

    if isinstance(leaf, (symbols.Set, symbols.Alias)):
        if leaf.dimension == 1:
            return [leaf]

        return [
            elem if isinstance(elem, (symbols.Set, symbols.Alias)) else None
            for elem in leaf.domain
        ]

    return [None]


def _index_components(
    given: Set | Alias | ImplicitSet | str,
) -> list[Set | Alias | None] | None:
    """Expand given indices into 1-dimensional sets occupying each of the
    positions it spans.

    - A 1-D set maps to the set itself.
    - A multi-dimensional set maps to its declared domain elements, one per position.
    - A multi-dimensional implicit set is unpacked across the positions it spans,
    recursively expanding any nested implicit sets in its domain.
    - A 1-D implicit set keeps the parent set A in its single position.
    - Anything else (string label, universe alias etc.) returns None to signal that
    none of its positions can be validated.
    """
    if (
        isinstance(given, implicits.ImplicitSet)
        and given.parent.dimension > 1
        and not is_universe_domain(given.domain)
    ):
        # Reinsert literals
        full_domain = list(given.domain)
        for position, label in given._scalar_domains:
            full_domain.insert(position, label)

        components: list[Set | Alias | None] = []
        for leaf in full_domain:
            components.extend(_expand_leaf(leaf))

        return components

    base = (
        given.parent
        if isinstance(given, (implicits.ImplicitSet, expression.ShiftExpression))
        else given
    )

    if isinstance(base, (symbols.Set, symbols.Alias)):
        if base.dimension == 1:
            return [base]

        return [
            leaf if isinstance(leaf, (symbols.Set, symbols.Alias)) else None
            for leaf in base.domain
        ]

    return None


def _is_literal_bound(given: Set | Alias | ImplicitSet) -> bool:
    container = given.container
    return any(bound is given for bound in container._literal_bound_sets)


def validate_one_dimensional_sets(
    given: Set | Alias | ImplicitSet,
    actual: str | Set | Alias,
) -> None:
    if type(actual) not in (symbols.Set, symbols.Alias):
        return

    actual = cast("Set | Alias", actual)

    # Two sets are domain-compatible when they lie on the same domain chain,
    # i.e. one is an ancestor of the other. GAMS accepts indexing with either
    # a subset or a superset of the declared domain, so the relationship must
    # be checked in both directions.
    given_path = get_domain_path(given)
    actual_name = (
        actual.alias_with.name if type(actual) is symbols.Alias else actual.name
    )

    if actual_name in given_path:
        return

    actual_path = get_domain_path(actual)
    given_name = given.alias_with.name if type(given) is symbols.Alias else given.name

    if given_name in actual_path:
        return

    if _is_literal_bound(given):
        return

    raise ValidationError(
        f"`Given set `{given.name}` is not a valid domain for declared"
        f" domain `{actual.name}`"
    )


def validate_type(domain: Iterable[object]) -> None:
    for given in domain:
        if type(given) not in (
            symbols.Set,
            symbols.Alias,
            symbols.UniverseAlias,
            implicits.ImplicitSet,
            Universe,
            str,
            int,
            EllipsisType,
            slice,
            expression.SetExpression,
            expression.ShiftExpression,
        ):
            raise TypeError(
                "Domain item must be type Set, Alias, ImplicitSet or str but"
                f" found `{type(given)}`"
            )


def _get_ellipsis_range(
    domain: Sequence[Set | Alias | UniverseAlias | Universe | str],
    given_domain: Sequence[Set | Alias | str | EllipsisType | slice],
) -> tuple[int, int]:
    start = 0
    end = len(domain)

    for item in given_domain:
        if type(item) is EllipsisType:
            break

        start += 1

    for item in reversed(given_domain):
        if type(item) is EllipsisType:
            break

        end -= 1

    return start, end


def _expand_ellipsis_slice(
    domain: Sequence[Set | Alias | UniverseAlias | Universe | str],
    indices: Sequence[Set | Alias | str | EllipsisType | slice],
) -> list:
    if len(domain) == 0:
        # If scalar, only correct indexing is [:] or [...]
        if len(indices) != 1:
            raise ValidationError(
                "Scalar values can only be indexed by '[:]' or '[...]'"
            )

        if type(indices[0]) not in (EllipsisType, slice):
            raise ValidationError(
                "Scalar values can only be indexed by '[:]' or '[...]'"
            )

        return []

    if sum(type(item) is EllipsisType for item in indices) > 1:
        raise ValidationError("There cannot be more than one ellipsis in indexing")

    new_domain: list = []
    index = 0
    for item in indices:
        dimension = getattr(item, "dimension", 1)

        if type(item) is EllipsisType:
            start, end = _get_ellipsis_range(domain, indices)
            new_domain.extend(domain[start:end])
            index = end
        elif type(item) is slice:
            new_domain.append(domain[index])
            index += dimension
        else:
            new_domain.append(item)
            index += dimension

    return new_domain


def validate_domain(
    symbol: Set
    | Alias
    | Parameter
    | Variable
    | Equation
    | ImplicitSet
    | ImplicitParameter
    | ImplicitVariable
    | Operation
    | Expression,
    indices: IndexType,
) -> list[ValidatedIndexType]:
    index_list = utils._to_list(indices)
    index_list = [str(elem) if type(elem) is int else elem for elem in index_list]

    # Indexing a symbol with its own declared domain is always valid. A scalar
    # is excluded since it must be indexed with [:] or [...].
    declared = symbol.domain
    if (
        declared
        and len(index_list) == len(declared)
        and all(given is d for given, d in zip(index_list, declared, strict=True))
    ):
        return index_list

    index_list = _expand_ellipsis_slice(declared, index_list)

    if symbol.container is not None and symbol.container._in_loop:
        return index_list

    if not get_option("VALIDATION") or not get_option("DOMAIN_VALIDATION"):
        return index_list

    validate_type(index_list)
    validate_container(symbol, index_list)
    validate_dimension(symbol, index_list)

    offset = 0
    for given in index_list:
        components = _index_components(given)

        if components is None:
            offset += getattr(given, "dimension", 1)
            continue

        for position, component in enumerate(components):
            actual = symbol.domain[offset + position]
            # Only a position declared over a concrete set can be validated;
            # skip the universe, relaxed labels, and literals.
            if component is None or not isinstance(
                actual, (symbols.Set, symbols.Alias)
            ):
                continue

            validate_one_dimensional_sets(component, actual)

        offset += len(components)

    return index_list


def validate_container(
    symbol: Set
    | Alias
    | Parameter
    | Variable
    | Equation
    | ImplicitSet
    | ImplicitParameter
    | ImplicitVariable
    | Operation
    | Expression,
    given_indices: Sequence[str | Set | Alias | UniverseAlias | Universe],
) -> None:
    for set in given_indices:
        if (
            isinstance(set, (symbols.Set, symbols.Alias, symbols.UniverseAlias))
            and set.container != symbol.container
        ):
            raise ValidationError(
                f"`Domain `{set}` must be in the same container with `{symbol}`"
            )


def validate_name(word: str) -> str:
    if not get_option("VALIDATION"):
        return word

    if word == "":
        raise ValueError("Symbol name cannot be an empty string.")

    if not isinstance(word, str):
        raise TypeError("Symbol name must be type str.")

    if word.lower() in RESERVED_WORDS:
        raise ValidationError(
            f"`{word}` is a reserved word in GAMS and cannot be used as a name."
            f" Choose another name, e.g. `{word}_1`."
        )

    if not re.match(NAME_MATCH_REGEX, word):
        raise ValidationError(
            f"`{word}` is an invalid GAMSPy symbol name. "
            "GAMSPy symbol names can only contain alphanumeric characters "
            "(letters and numbers) and the '_' character. They must start "
            "with a letter. They also shouldn't be more than 63 characters."
        )
    return word


def validate_model(
    equations: Iterable[Equation],
    matches: dict[
        Equation | Sequence[Equation],
        Variable | Sequence[Variable],
    ]
    | None,
    problem: Problem | str,
    sense: str | Sense,
) -> tuple[Problem, Sense]:
    if not get_option("VALIDATION"):
        if isinstance(problem, str):
            problem = Problem(problem.upper())

        if isinstance(sense, str):
            sense = Sense(sense.upper())

        return problem, sense

    if isinstance(problem, str):
        if problem.upper() not in Problem.values():
            raise ValueError(
                f"Allowed problem types: {Problem.values()} but found {problem}."
            )

        problem = Problem(problem.upper())

    if isinstance(sense, str):
        if sense.upper() not in Sense.values():
            raise ValueError(
                f"Allowed sense values: {Sense.values()} but found {sense}."
            )

        sense = Sense(sense.upper())

    if problem not in (Problem.CNS, Problem.MCP):
        if not isinstance(equations, Iterable):
            raise TypeError(
                f"`equations` must be an Iterable but found {type(equations)}"
            )

        for equation in equations:
            if isinstance(equation, expression.Expression):
                raise TypeError(
                    f"Each given equation in `equations` argument must be a type of Equation but found an expression: {equation.getDeclaration()}."
                    f"Equation definitions must use either `[:]` or `[...]` after the python variable name for the definition to register. "
                    f"For example: \n\n\teq_name = gp.Equation(..., name='eq_name', ...)\n\teq_name[...] = LHS == RHS\n\nFailure to add `[:]` or `[...]`, like in the following:\n\n\t"
                    f"eq_name = LHS == RHS\n\njust redefines the Python variable `eq_name` as an expression, but does not define the equation `eq_name`. "
                    "This issue stems from the lack of assignment operator overloading in Python.\n"
                    f"You can verify that the equation `eq_name` has been defined by printing its definition:\n\n\t"
                    f"print(eq_name.getDefinition())"
                )

            if not isinstance(equation, symbols.Equation):
                raise ValueError("`equations` must be a list of Equation objects")

    if matches is not None:
        if not isinstance(matches, dict):
            raise TypeError(f"`matches` must be of type dict but found {type(matches)}")

        if any(
            not isinstance(key, (symbols.Equation, Sequence))
            or not isinstance(value, (symbols.Variable, Sequence))
            or (isinstance(key, Sequence) and isinstance(value, Sequence))
            for key, value in matches.items()
        ):
            raise TypeError(
                "Possible syntaxes for the elements of the `matches` dictionary: Equation:Variable, Equation:Sequence[Variable], or Sequence[Equation]:Variable"
            )

    if problem == Problem.EMP:
        for equation in equations:
            assert equation._definition is not None
            symbol_names = expression.find_symbols(equation._definition)
            if any(name.endswith("gpauto") for name in symbol_names):
                raise ValidationError(
                    f"{equation.name} contains symbols with autogenerated names. "
                    "EMP models cannot contain a symbol with an autogenerated name. "
                    "Please specify the `name` argument for all symbols you use in "
                    "EMP models."
                )

    return problem, sense


def validate_model_name(name: str) -> str:
    if not get_option("VALIDATION"):
        return name

    if len(name) == 0:
        raise ValueError("Model name must be at least one character.")

    if len(name) > GAMS_SYMBOL_MAX_LENGTH:
        raise ValueError(
            f"Model 'name' is too long, max is {GAMS_SYMBOL_MAX_LENGTH} characters"
        )

    if name[0] == "_":
        raise ValidationError("Valid GAMS names cannot begin with a '_' character.")

    if not all(True if i == "_" else i.isalnum() for i in name):
        raise ValidationError(
            f"`{name}` is an invalid model name. "
            "Model names can only contain alphanumeric characters "
            "(letters and numbers) and the '_' character."
        )

    return name


def validate_options(options: Options | None) -> None:
    if not get_option("VALIDATION") or options is None:
        return

    if not isinstance(options, Options):
        raise TypeError(f"`options` must be of type Option but found {type(options)}")

    if options.monitor_process_tree_memory:
        raise ValidationError(
            "`monitor_process_tree_memory` can only be set on container creation!"
        )


def validate_solver_args(
    system_directory: str,
    backend: Literal["local", "engine", "neos"],
    solver: str,
    problem: Problem | str,
    options: Options | None,
    output: TextIO | None,
) -> None:
    if not get_option("VALIDATION"):
        return

    validate_options(options)

    # Check validity of output
    if output is not None and (
        not hasattr(output, "write") or not hasattr(output, "flush")
    ):
        raise ValidationError(
            "`output` must write and flush operations but found"
            f" {type(output)} which does not support them."
        )

    # Check validity of solver
    if not isinstance(solver, str):
        raise TypeError("`solver` argument must be a string.")

    if backend == "neos" and solver.lower() in ("mpsge", "kestrel"):
        raise ValidationError(f"`{solver}` is not a valid solver for NEOS Server.")

    if backend == "engine" and solver.lower() == "mpsge":
        raise ValidationError(f"`{solver}` is not a valid solver for GAMS Engine.")

    # No need to check whether the solver is installed on client's machine for NEOS or ENGINE.
    if (
        backend == "local"
        and get_option("VALIDATION")
        and get_option("SOLVER_VALIDATION")
    ):
        installed_solvers = utils.getInstalledSolvers(system_directory)
        if solver.upper() not in installed_solvers:
            raise ValidationError(
                f"Provided solver name `{solver}` is not installed on your"
                f" machine. Install `{solver}` with `gamspy install solver"
                f" {solver.lower()}`"
            )

        capabilities = utils.getSolverCapabilities(system_directory)
        if str(problem).upper() not in capabilities[solver.upper()]:
            raise ValidationError(
                f"Given solver `{solver}` is not capable of solving given"
                f" problem type `{problem}`. See capability matrix "
                "(https://www.gams.com/latest/docs/S_MAIN.html#SOLVERS_MODEL_TYPES)"
                " to choose a suitable solver"
            )


def _check_ambiguity(
    allow_ambiguous_equations: str, problem: Problem, equation: Equation
) -> None:
    if allow_ambiguous_equations == "auto":
        if problem in {
            Problem.MCP,
            Problem.EMP,
            Problem.MPEC,
            Problem.RMPEC,
        }:
            equation._check_ambiguity()
    elif allow_ambiguous_equations == "no":
        equation._check_ambiguity()


def validate_equations(model: Model) -> None:
    if not get_option("VALIDATION"):
        return

    # We don't have the definitions of equations as an expression tree if the container
    # is restarted. We have it instead as a string. Hence, do not try to do validation.
    if model.container._is_restarted:
        return

    # Equations might have been declared and/or defined with addGamsCode
    if model.container._arbitrary_code_executed:
        return

    # We don't have the definition of MPSGE equations since they are autogenerated on the GAMS side.
    if (
        model.problem == Problem.MCP
        and model.name.lower() in model.container._mpsge_models
    ):
        return

    allow_ambiguous_equations = get_option("ALLOW_AMBIGUOUS_EQUATIONS").lower()

    for equation in model.equations:
        if equation._definition is None:
            if equation.dimension == 0:
                name = equation.name
                raise ValidationError(
                    f"`{name}` has been declared as a scalar equation but no equation definition was found.\n"
                    f"The definition of `{name}` must use either `[:]` or `[...]` after the python variable name for the definition to register. "
                    f"For example: \n\n\t{name} = gp.Equation(..., name='{name}', ...)\n\t{name}[...] = LHS == RHS\n\nFailure to add `[:]` or `[...]`, like in the following:\n\n\t"
                    f"{name} = LHS == RHS\n\njust redefines the Python variable `{name}` as an expression, but does not define the equation `{name}`. "
                    "This issue stems from the lack of assignment operator overloading in Python.\n"
                    f"You can verify that the equation `{name}` has been defined by printing its definition:\n\n\t"
                    f"print({name}.getDefinition())"
                )

            raise ValidationError(
                f"`{equation.name}` has been declared as an equation but no equation definition was found."
            )

        _check_ambiguity(allow_ambiguous_equations, model.problem, equation)

    if model._matches is None:
        return

    for key in model._matches:
        if isinstance(key, symbols.Equation):
            key = [key]

        for equation in key:
            _check_ambiguity(allow_ambiguous_equations, model.problem, equation)


def validate_global_options(options: Options | None) -> Options:
    if not get_option("VALIDATION"):
        if options is None:
            return Options()
        elif isinstance(options, dict):
            return Options.fromGams(options)

        return options

    if options is not None and not isinstance(options, Options):
        raise TypeError(f"`options` must be of type Option but found {type(options)}")

    if isinstance(options, Options):
        options_dict = options.model_dump(exclude_none=True)
        if any(option in options_dict for option in CONTAINER_FORBIDDEN_OPTIONS):
            raise ValidationError(
                f"The following model options cannot be provided at Container creation time: {', '.join(CONTAINER_FORBIDDEN_OPTIONS)}."
            )

        if any(option in options_dict for option in EXECUTION_OPTIONS):
            raise ValidationError(
                f"The following runtime options cannot be provided at Container creation time: {', '.join(EXECUTION_OPTIONS.keys())}."
            )

    if options is None:
        return Options()

    return options


def _get_def_file(system_directory: str, solver: str) -> str:
    solver_name = solver.upper()
    def_file_path = os.path.join(system_directory, f"opt{solver.lower()}.def")

    if solver_name == "CONOPT4":
        return os.path.join(system_directory, "optconopt.def")

    if solver_name == "EXAMINER2":
        return os.path.join(system_directory, "optexaminer.def")

    if solver_name == "IPOPTH":
        return os.path.join(system_directory, "optipopt.def")

    return def_file_path


class OptMsgType(IntEnum):
    """Message types reported by the GAMS option API through ``optGetMessage``."""

    INPUT_ECHO = 0
    HELP = 1
    DEFINE_ERROR = 2
    VALUE_ERROR = 3
    VALUE_WARNING = 4
    DEPRECATED = 5
    FILE_ENTER = 6
    FILE_LEAVE = 7
    TOO_MANY_MSGS = 8
    USER_ERROR = 9


_OPTION_ERRORS = frozenset(
    {OptMsgType.DEFINE_ERROR, OptMsgType.VALUE_ERROR, OptMsgType.USER_ERROR}
)
_OPTION_WARNINGS = frozenset({OptMsgType.VALUE_WARNING, OptMsgType.DEPRECATED})

_option_handles: dict[str, object] = {}
_option_handles_lock = threading.Lock()


def _get_option_handle(system_directory: str, solver: str) -> object:
    solver_def_file = _get_def_file(system_directory, solver)
    option_handle = _option_handles.get(solver_def_file)
    if option_handle is not None:
        return option_handle

    option_handle = new_optHandle_tp()
    rc, msg = optCreateD(option_handle, system_directory, GMS_SSSIZE)

    # Return code 0 means there is an error. Weird but this is what we have to work with.
    if rc == 0:
        raise RuntimeError(msg)

    # Check the validity of the .def file.
    if optReadDefinition(option_handle, solver_def_file):
        msg_list = [
            optGetMessage(option_handle, i + 1)
            for i in range(optMessageCount(option_handle))
        ]
        optFree(option_handle)

        if any(msg[1] == OptMsgType.DEFINE_ERROR for msg in msg_list):
            raise ValidationError(
                f"Provided solver name `{solver}` is not installed on your"
                f" machine. Install `{solver}` with `gamspy install solver"
                f" {solver.lower()}`"
            )

        raise RuntimeError(  # pragma: no cover
            f"Error while processing {solver_def_file}. Log messages: {msg_list}"
        )

    optClearMessages(option_handle)
    _option_handles[solver_def_file] = option_handle

    return option_handle


def validate_solver_options(
    system_directory: str, options_file_name: str, solver: str
) -> None:
    if not get_option("VALIDATION"):
        return

    with _option_handles_lock:
        option_handle = _get_option_handle(system_directory, solver)

        # Values read from an earlier options file must not carry over.
        optResetAll(option_handle)
        optClearMessages(option_handle)

        # Check the validity of the parameters
        read_failed = optReadParameterFile(option_handle, options_file_name)
        msg_list = [
            optGetMessage(option_handle, i + 1)
            for i in range(optMessageCount(option_handle))
        ]
        optClearMessages(option_handle)

    if read_failed:
        raise RuntimeError(f"Error while reading {options_file_name}")

    error_messages = [m[0] for m in msg_list if m[1] in _OPTION_ERRORS]
    if error_messages:
        error_message = "\n".join(error_messages)
        raise ValidationError(
            f"Error while reading the parameter file: \n\n{error_message}"
        )

    warning_messages = [m[0] for m in msg_list if m[1] in _OPTION_WARNINGS]
    if warning_messages:
        warning_message = "\n".join(warning_messages)
        warnings.warn(
            f"Warning while reading the parameter file: \n\n{warning_message}",
            stacklevel=_user_stacklevel(),
        )


def _user_stacklevel() -> int:
    package_dir = os.path.dirname(__file__) + os.sep
    level = 1
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(package_dir):
        frame = frame.f_back
        level += 1

    return level
