from __future__ import annotations

import ctypes
import math
import os
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from gams.core.cfg import GMS_SSSIZE
from gams.core.gev import (
    gevCreateD,
    gevFree,
    gevHandleToPtr,
    gevInitEnvironmentLegacy,
    new_gevHandle_tp,
)
from gams.core.gmo import (
    doubleArray,
    gmoCreateD,
    gmoFree,
    gmoGetEquL,
    gmoGetEquM,
    gmoGetEquMatch,
    gmoGetEquNameOne,
    gmoGetEquType,
    gmoGetIndicatorMap,
    gmoGetMatrixRow,
    gmoGetRhs,
    gmoGetVarL,
    gmoGetVarLower,
    gmoGetVarM,
    gmoGetVarNameOne,
    gmoGetVarType,
    gmoGetVarUpper,
    gmoLoadDataLegacy,
    gmoM,
    gmoMinfSet,
    gmoN,
    gmoNZ,
    gmoObjReform,
    gmoObjRow,
    gmoObjVar,
    gmoPinfSet,
    gmoRegisterEnvironment,
    intArray,
    new_gmoHandle_tp,
)
from gams.core.opt import (
    new_optHandle_tp,
    optCreateD,
    optFree,
    optHandleToPtr,
    optReadDefinitionFromPChar,
    optReadFromStr,
)

import gamspy as gp
from gamspy._backend.backend import backend_factory
from gamspy._model_instance_statistics import ModelStatistics, compute_statistics
from gamspy.exceptions import GamspyException

if TYPE_CHECKING:
    from gamspy import Container, Model, ModelStatus, Sense
    from gamspy._options import Options

EQUATION_TYPES = np.array(
    ["=E=", "=G=", "=L=", "=N=", "=X=", "=C=", "=B="], dtype=object
)
VARIABLE_TYPES = np.array(
    ["continuous", "binary", "integer", "sos1", "sos2", "semicont", "semiint"],
    dtype=object,
)
MAX_SHOWN_EQUATIONS = 5


@dataclass(eq=False)
class ModelInstance:
    """
    Generated model instance of a :meth:`Model <gamspy.Model>` with the current data.

    Attributes
    ----------
    equations : pd.DataFrame
        One row per generated equation with columns name, type, rhs, nonlinear, symbol,
        level, and marginal. The level is the value of the left-hand side at the current
        levels of the variables. Constant terms are part of the rhs. Marginals are NaN if
        the last solve did not return any, which is the case for most MIP solvers.
    variables : pd.DataFrame
        One row per generated variable with columns name, type, lower, upper, level,
        marginal, and symbol.
    jacobian : pd.DataFrame
        One row per nonzero with columns equation, variable, coefficient, nonlinear,
        equation_index, and variable_index. The coefficient of a nonlinear entry is its
        derivative at the current level values. The indices are the positions of the
        equation and the variable in equations and variables.
    indicators : pd.DataFrame
        One row per native indicator constraint with columns equation, variable, and value.
        The equation is enforced only when the binary variable equals the value.
    objective_variable : str | None
        Name of the objective variable, if the model has one.
    objective : pd.DataFrame
        The objective as a function of the other variables. One row per variable with
        columns variable, coefficient, nonlinear, and variable_index. Constant terms are
        not included. The objective variable is substituted only if it is free and
        appears linearly in exactly one equation, which is an equality. Otherwise, it is
        the only row.
    sense : Sense | None
        Sense of the optimization, or None if objective is empty.
    matches : pd.DataFrame
        One row per equation that is matched to a variable in an MCP or MPEC model with
        columns equation, variable, equation_index, and variable_index.
    status : ModelStatus
        Status of the model when the instance was generated. NotSolved if the model has
        not been solved.
    """

    equations: pd.DataFrame
    variables: pd.DataFrame
    jacobian: pd.DataFrame
    indicators: pd.DataFrame
    objective_variable: str | None
    objective: pd.DataFrame = field(default_factory=pd.DataFrame)
    sense: Sense | None = None

    # Positions of the objective variable and the equation that defines it, if the
    # variable can be substituted.
    _substituted_equations: list[int] = field(default_factory=list)
    _substituted_variables: list[int] = field(default_factory=list)

    matches: pd.DataFrame = field(default_factory=pd.DataFrame)
    status: ModelStatus = field(default_factory=lambda: gp.ModelStatus.NotSolved)

    def __repr__(self) -> str:
        return (
            f"ModelInstance(equations={len(self.equations)}, "
            f"variables={len(self.variables)}, nonzeros={len(self.jacobian)})"
        )

    def statistics(self, *, include_nonlinear: bool = False) -> ModelStatistics:
        """
        Summarizes the size and the coefficient ranges of the model instance.

        The equation that defines the objective is reported as the objective instead of
        as an equation if the objective variable can be substituted.

        Parameters
        ----------
        include_nonlinear : bool, optional
            Whether the ranges contain the coefficients of nonlinear entries, which
            change with the levels of the variables. By default False.

        Returns
        -------
        ModelStatistics

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["i1", "i2"])
        >>> p = gp.Parameter(m, "p", domain=i, records=[("i1", 2), ("i2", 3000)])
        >>> x = gp.Variable(m, "x", domain=i, type="positive")
        >>> x.up[i] = 100
        >>> e = gp.Equation(m, "e", domain=i)
        >>> e[i] = p[i] * x[i] >= 5
        >>> model = gp.Model(m, "test", equations=[e], problem="LP", sense="MIN", objective=gp.Sum(i, x[i]))
        >>> statistics = model.getModelInstance().statistics()
        >>> statistics
        ModelStatistics
          Equations        2 (0 nonlinear)
          Variables        2 (0 discrete, 0 fixed, 0 free)
          Nonzeros         2 (0 nonlinear)
          Objective        2 nonzeros (0 nonlinear)
          Matrix range     [2e+00, 3e+03]
          Objective range  [1e+00, 1e+00]
          RHS range        [5e+00, 5e+00]
          Bounds range     [1e+02, 1e+02]
          Row scale range  [5e+00, 3e+03]
        >>> statistics.equations
            name symbol  count     min     max  ratio  row_scale
        0  e(i1)      e      1     2.0     2.0    1.0        5.0
        1  e(i2)      e      1  3000.0  3000.0    1.0     3000.0

        """
        return compute_statistics(self, include_nonlinear)


def get_control_file(container: Container) -> str:
    return os.path.join(container._process_directory, "gamscntr.dat")


def create_handles(system_directory: str) -> tuple[object, object]:
    gev = new_gevHandle_tp()
    ret = gevCreateD(gev, system_directory, GMS_SSSIZE)
    if not ret[0]:
        raise GamspyException(ret[1])

    gmo = new_gmoHandle_tp()
    ret = gmoCreateD(gmo, system_directory, GMS_SSSIZE)
    if not ret[0]:
        gevFree(gev)
        raise GamspyException(ret[1])

    return gev, gmo


def free_handles(gmo: object, gev: object) -> None:
    gmoFree(gmo)
    gevFree(gev)


def load_instance(gev: object, gmo: object, control_file: str) -> None:
    if gevInitEnvironmentLegacy(gev, control_file) != 0:
        raise GamspyException("Could not initialize model instance")

    gmoRegisterEnvironment(gmo, gevHandleToPtr(gev))
    ret = gmoLoadDataLegacy(gmo)
    if ret[0] != 0:
        raise GamspyException(f"Could not load model instance: {ret[1]}")


def generate_model_instance(model: Model, options: Options) -> ModelInstance:
    container = model.container
    control_file = get_control_file(container)
    indicators = model._get_indicators()

    model._add_runtime_options(options)
    # GAMS passes the marginals only to solvers that use them. CONVERT does and supports
    # all problem types. It does not run because of justScrDir.
    solver_file = os.path.join(container._process_directory, "instance_solver.txt")
    if os.path.isfile(solver_file):
        os.remove(solver_file)
    container._add_statement(f"$setLocal gamspy_solver %system.{model.problem}%")
    container._add_statement(f'$echo %gamspy_solver% > "{solver_file}"')
    container._add_statement(f"option {model.problem} = convert;")
    container._add_statement(f"{model.name}.justScrDir = 1;")
    container._add_statement(f"{model.name}.dictFile = 1;")
    sense = model.sense
    container._add_statement(model._generate_solve_string() + ";")
    # The solve string replaces FEASIBILITY with MIN.
    model.sense = sense
    container._add_statement(f"option {model.problem} = %gamspy_solver%;")

    with options._temporary_extra_options({"solvercntr": control_file}):
        runner = backend_factory(container, options, output=container.output)
        try:
            runner.run()
        except GamspyException as exception:
            # GAMS did not reach the statement that restores the solver.
            if os.path.isfile(solver_file):
                with open(solver_file, encoding="utf-8") as file:
                    solver = file.read().strip()
                container._add_statement(f"option {model.problem} = {solver};")
                container._add_statement(f"{model.name}.justScrDir = 0;")

            # Without a listing file, there might be one of an earlier job.
            if options.write_listing_file is False:
                raise
            listing_file = options.listing_file or runner.job_name + ".lst"
            message = _get_evaluation_error_message(str(listing_file))
            if message is None:
                raise
            # The original message lists every equation.
            raise GamspyException(message, exception.return_code) from None

    gev, gmo = create_handles(container.system_directory)
    opt = None
    try:
        if indicators:
            opt = _create_indicator_options(container.system_directory, indicators)

        load_instance(gev, gmo, control_file)
        gmoPinfSet(gmo, math.inf)
        gmoMinfSet(gmo, -math.inf)

        instance = _read_instance(gmo, opt)
    finally:
        if opt is not None:
            optFree(opt)
        free_handles(gmo, gev)

    if not instance.objective.empty:
        instance.sense = sense

    instance.status = model.status
    if model._marginals == 0:
        # GAMS passes missing marginals as zeros.
        instance.equations["marginal"] = math.nan
        instance.variables["marginal"] = math.nan

    # The equations that make GAMS generate the binary variables of native indicators
    # always hold and are not written by the user.
    generation_equations = [
        equation._indicator[3].name
        for equation in model._indicator_equations
        if equation._indicator is not None
    ]
    if generation_equations:
        _drop_equations(instance, generation_equations)

    return instance


def _get_evaluation_error_message(listing_file: str) -> str | None:
    if not os.path.isfile(listing_file):
        return None

    with open(listing_file, encoding="utf-8", errors="replace") as file:
        _, header, analysis = file.read().rpartition("Model Analysis")

    errors = dict.fromkeys(re.findall(r"Exec Error at line \d+: (.+)", analysis))
    if not header or not errors:
        return None

    # Rows without variables that cannot hold. GAMS lists them by name.
    if any("rhs value" in error.lower() for error in errors):
        return None

    message = (
        "The model instance cannot be generated because some expressions cannot be"
        " evaluated with the current data and levels of the variables:\n"
    )
    message += "".join(f"  {error.strip()}\n" for error in errors)

    # GAMS does not name scalar equations.
    equations = re.findall(r'Evaluation error\(s\) in equation "(.+)"', analysis)
    if equations:
        message += f"Equations: {', '.join(equations[:MAX_SHOWN_EQUATIONS])}"
        if len(equations) > MAX_SHOWN_EQUATIONS:
            message += f", and {len(equations) - MAX_SHOWN_EQUATIONS} more"
        message += "\n"

    return (
        f"{message}Change the data or the levels, or add bounds that keep the variables"
        " in the domain of the functions, e.g. a small positive lower bound for a"
        f" variable in a logarithm. Check {listing_file} for more information."
    )


def _drop_equations(instance: ModelInstance, symbols: list[str]) -> None:
    keep = ~instance.equations["symbol"].isin(symbols).to_numpy()
    positions = np.cumsum(keep) - 1

    for name in ("jacobian", "matches"):
        frame = getattr(instance, name)
        frame = frame[keep[frame["equation_index"]]]
        frame = frame.assign(equation_index=positions[frame["equation_index"]])
        setattr(instance, name, frame.reset_index(drop=True))
    instance.equations = instance.equations[keep].reset_index(drop=True)
    instance._substituted_equations = positions[
        instance._substituted_equations
    ].tolist()


def _create_indicator_options(system_directory: str, indicators: list[str]) -> object:
    opt = new_optHandle_tp()
    ret = optCreateD(opt, system_directory, GMS_SSSIZE)
    if not ret[0]:
        raise GamspyException(ret[1])

    if optReadDefinitionFromPChar(opt, "indic indicator\n")[0] != 0:
        optFree(opt)
        raise GamspyException("Could not read the native indicator constraints")

    for indicator in indicators:
        optReadFromStr(opt, indicator)

    return opt


def _read_indicators(
    gmo: object,
    opt: object | None,
    equation_names: list[str],
    variable_names: list[str],
) -> pd.DataFrame:
    count = 0
    m = gmoM(gmo)
    rows, columns, values = intArray(m), intArray(m), intArray(m)
    if opt is not None:
        ret = gmoGetIndicatorMap(gmo, optHandleToPtr(opt), 1, 0, rows, columns, values)
        if ret[0] != 0:
            raise GamspyException("Could not read the native indicator constraints")
        count = ret[1]

    return pd.DataFrame(
        {
            "equation": [equation_names[rows[k]] for k in range(count)],
            "variable": [variable_names[columns[k]] for k in range(count)],
            "value": [values[k] for k in range(count)],
        }
    )


def _to_numpy(array: doubleArray | intArray, size: int) -> np.ndarray:
    ctype = ctypes.c_double if isinstance(array, doubleArray) else ctypes.c_int
    buffer = (ctype * size).from_address(int(array.cast()))
    return np.ctypeslib.as_array(buffer).copy()


def _symbol_names(names: list[str]) -> list[str]:
    return [name.partition("(")[0] for name in names]


def _read_instance(gmo: object, opt: object | None) -> ModelInstance:
    m, n, nz = gmoM(gmo), gmoN(gmo), gmoNZ(gmo)

    # TODO: Ask for a bulk api from the maintainers of gmo.
    equation_names = [gmoGetEquNameOne(gmo, i) for i in range(m)]
    variable_names = [gmoGetVarNameOne(gmo, j) for j in range(n)]

    row_start = intArray(m + 1)
    column_index = intArray(nz)
    values = doubleArray(nz)
    nonlinear = intArray(nz)
    if gmoGetMatrixRow(gmo, row_start, column_index, values, nonlinear) != 0:
        raise GamspyException("Could not read the matrix of the model instance")
    row_starts = _to_numpy(row_start, m + 1)
    rows = np.repeat(np.arange(m), np.diff(row_starts))
    columns = _to_numpy(column_index, nz).astype(np.int64)
    coefficients = _to_numpy(values, nz)
    is_nonlinear = _to_numpy(nonlinear, nz) != 0

    equation_types = intArray(m)
    rhs = doubleArray(m)
    equation_level = doubleArray(m)
    equation_marginal = doubleArray(m)
    equation_match = intArray(m)
    gmoGetEquType(gmo, equation_types)
    gmoGetRhs(gmo, rhs)
    gmoGetEquL(gmo, equation_level)
    gmoGetEquM(gmo, equation_marginal)
    gmoGetEquMatch(gmo, equation_match)
    equations = pd.DataFrame(
        {
            "name": equation_names,
            "type": EQUATION_TYPES[_to_numpy(equation_types, m)],
            "rhs": _to_numpy(rhs, m),
            "nonlinear": np.bincount(rows[is_nonlinear], minlength=m) > 0,
            "symbol": _symbol_names(equation_names),
            "level": _to_numpy(equation_level, m),
            "marginal": _to_numpy(equation_marginal, m),
        }
    )

    variable_types = intArray(n)
    lower = doubleArray(n)
    upper = doubleArray(n)
    level = doubleArray(n)
    marginal = doubleArray(n)
    gmoGetVarType(gmo, variable_types)
    gmoGetVarLower(gmo, lower)
    gmoGetVarUpper(gmo, upper)
    gmoGetVarL(gmo, level)
    gmoGetVarM(gmo, marginal)
    variables = pd.DataFrame(
        {
            "name": variable_names,
            "type": VARIABLE_TYPES[_to_numpy(variable_types, n)],
            "lower": _to_numpy(lower, n),
            "upper": _to_numpy(upper, n),
            "level": _to_numpy(level, n),
            "marginal": _to_numpy(marginal, n),
            "symbol": _symbol_names(variable_names),
        }
    )

    jacobian = pd.DataFrame(
        {
            "equation": equations["name"].array[rows],
            "variable": variables["name"].array[columns],
            "coefficient": coefficients,
            "nonlinear": is_nonlinear,
            "equation_index": rows,
            "variable_index": columns,
        }
    )

    match = _to_numpy(equation_match, m).astype(np.int64)
    matched_rows = np.flatnonzero(match >= 0)
    matched_columns = match[matched_rows]
    matches = pd.DataFrame(
        {
            "equation": equations["name"].array[matched_rows],
            "variable": variables["name"].array[matched_columns],
            "equation_index": matched_rows,
            "variable_index": matched_columns,
        }
    )

    objective_variable = None
    objective_columns = np.empty(0, dtype=np.int64)
    objective_coefficients = np.empty(0)
    objective_nonlinear = np.empty(0, dtype=bool)
    substituted_equations, substituted_variables = [], []
    objective_index = gmoObjVar(gmo)
    if 0 <= objective_index < n:
        objective_variable = variable_names[objective_index]
        # GMO does not substitute the objective variable if it is the only variable, e.g.
        # because the conditions of the other equations exclude all of their elements.
        is_only_variable = (
            n == 1
            and nz == 1
            and coefficients[0] != 0
            and not is_nonlinear[0]
            and equations.loc[rows[0], "type"] == "=E="
            and variables.loc[0, "lower"] == -math.inf
            and variables.loc[0, "upper"] == math.inf
        )
        if gmoObjReform(gmo) or is_only_variable:
            # Solve the objective row for the objective variable.
            objective_row = gmoObjRow(gmo)
            entries = slice(row_starts[objective_row], row_starts[objective_row + 1])
            others = columns[entries] != objective_index
            pivot = coefficients[entries][~others]
            objective_columns = columns[entries][others]
            objective_coefficients = -coefficients[entries][others] / pivot
            objective_nonlinear = is_nonlinear[entries][others]
            substituted_equations = [objective_row]
            substituted_variables = [objective_index]
        else:
            objective_columns = np.array([objective_index])
            objective_coefficients = np.ones(1)
            objective_nonlinear = np.zeros(1, dtype=bool)

    objective = pd.DataFrame(
        {
            "variable": variables["name"].array[objective_columns],
            "coefficient": objective_coefficients,
            "nonlinear": objective_nonlinear,
            "variable_index": objective_columns,
        }
    )

    return ModelInstance(
        equations=equations,
        variables=variables,
        jacobian=jacobian,
        indicators=_read_indicators(gmo, opt, equation_names, variable_names),
        objective_variable=objective_variable,
        objective=objective,
        matches=matches,
        _substituted_equations=substituted_equations,
        _substituted_variables=substituted_variables,
    )
