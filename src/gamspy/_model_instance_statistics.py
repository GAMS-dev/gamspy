from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from gamspy import ModelInstance

RANGE_LABELS = {
    "matrix": "Matrix",
    "objective": "Objective",
    "rhs": "RHS",
    "bounds": "Bounds",
    "row_scale": "Row scale",
}


@dataclass(eq=False)
class ModelStatistics:
    """
    Size and coefficient ranges of a :meth:`ModelInstance <gamspy.ModelInstance>`.

    Ranges are computed over absolute values without zeros and infinities. They have the
    columns count (number of values), min, max, and ratio (max / min). If there are no
    values, count is 0 and the other columns are NaN.

    Attributes
    ----------
    counts : pd.Series
        Number of equations, nonlinear_equations, variables, discrete_variables,
        fixed_variables, free_variables, nonzeros, nonlinear_nonzeros,
        objective_nonzeros, and nonlinear_objective_nonzeros.
    ranges : pd.DataFrame
        One range for each of matrix, objective, rhs, bounds, and row_scale.
    symbols : pd.DataFrame
        Range of the matrix coefficients per pair of equation and variable symbol, and
        the number of positive and negative coefficients in it.
    equations : pd.DataFrame
        Range of the matrix coefficients per equation with columns name, symbol, count,
        min, max, ratio, and row_scale. The row scale is defined as in GAMS/Examiner: the
        largest of ``abs(rhs)`` and ``abs(coefficient) * max(1, abs(level))`` over the
        entries of the equation, including the nonlinear ones. The index is the same as
        in the equations of the instance.
    variables : pd.DataFrame
        Range of the matrix coefficients per variable with columns name, symbol, count,
        min, max, and ratio. The index is the same as in the variables of the instance.
    """

    counts: pd.Series
    ranges: pd.DataFrame
    symbols: pd.DataFrame
    equations: pd.DataFrame
    variables: pd.DataFrame

    def __repr__(self) -> str:
        counts = self.counts
        lines = [
            "ModelStatistics",
            f"  Equations        {counts['equations']}"
            f" ({counts['nonlinear_equations']} nonlinear)",
            f"  Variables        {counts['variables']}"
            f" ({counts['discrete_variables']} discrete,"
            f" {counts['fixed_variables']} fixed, {counts['free_variables']} free)",
            f"  Nonzeros         {counts['nonzeros']}"
            f" ({counts['nonlinear_nonzeros']} nonlinear)",
            f"  Objective        {counts['objective_nonzeros']} nonzeros"
            f" ({counts['nonlinear_objective_nonzeros']} nonlinear)",
        ]
        for key, label in RANGE_LABELS.items():
            row = self.ranges.loc[key]
            value = f"[{row['min']:.0e}, {row['max']:.0e}]" if row["count"] else "-"
            lines.append(f"  {label + ' range':<17}{value}")

        return "\n".join(lines)


def _magnitudes(values: pd.Series) -> pd.Series:
    magnitudes = values.abs()
    return magnitudes.where((magnitudes > 0) & np.isfinite(magnitudes))


def _add_ratio(ranges: pd.DataFrame) -> pd.DataFrame:
    return ranges.assign(ratio=ranges["max"] / ranges["min"])


def _ranges_by_index(
    magnitudes: pd.Series, index: pd.Series, frame: pd.DataFrame
) -> pd.DataFrame:
    grouped = magnitudes.groupby(index)
    ranges = pd.DataFrame(
        {"count": grouped.count(), "min": grouped.min(), "max": grouped.max()}
    ).reindex(frame.index)
    ranges["count"] = ranges["count"].fillna(0).astype(np.int64)
    return frame[["name", "symbol"]].join(_add_ratio(ranges))


def _ranges_by_symbol(
    equations: pd.DataFrame,
    variables: pd.DataFrame,
    jacobian: pd.DataFrame,
    magnitudes: pd.Series,
) -> pd.DataFrame:
    # Grouping by codes is faster than by names and keeps the order of the model.
    equation_codes, equation_symbols = pd.factorize(equations["symbol"])
    variable_codes, variable_symbols = pd.factorize(variables["symbol"])
    entries = pd.DataFrame(
        {
            "equation": equation_codes[jacobian["equation_index"]],
            "variable": variable_codes[jacobian["variable_index"]],
            "magnitude": magnitudes,
            "positive": magnitudes.notna() & (jacobian["coefficient"] > 0),
            "negative": magnitudes.notna() & (jacobian["coefficient"] < 0),
        }
    )
    symbols = entries.groupby(["equation", "variable"]).agg(
        count=("magnitude", "count"),
        positive=("positive", "sum"),
        negative=("negative", "sum"),
        min=("magnitude", "min"),
        max=("magnitude", "max"),
    )
    symbols.index = pd.MultiIndex.from_arrays(
        [
            equation_symbols[symbols.index.get_level_values("equation").to_numpy()],
            variable_symbols[symbols.index.get_level_values("variable").to_numpy()],
        ],
        names=["equation", "variable"],
    )
    return _add_ratio(symbols)


def compute_statistics(
    instance: ModelInstance, include_nonlinear: bool
) -> ModelStatistics:
    # The user might have sorted the frames in place.
    all_equations = instance.equations.sort_index()
    all_variables = instance.variables.sort_index()
    equations = all_equations.drop(index=instance._substituted_equations)
    variables = all_variables.drop(index=instance._substituted_variables)
    objective = instance.objective

    is_constraint = np.ones(len(all_equations), dtype=bool)
    is_constraint[instance._substituted_equations] = False
    jacobian = instance.jacobian[is_constraint[instance.jacobian["equation_index"]]]

    matrix_magnitudes = _magnitudes(jacobian["coefficient"])
    objective_magnitudes = _magnitudes(objective["coefficient"])

    levels = all_variables["level"].abs().clip(lower=1).to_numpy()
    terms = matrix_magnitudes * levels[jacobian["variable_index"]]
    row_scale = (
        terms.groupby(jacobian["equation_index"])
        .max()
        .reindex(equations.index)
        .fillna(0)
        .clip(lower=equations["rhs"].abs())
    )

    if not include_nonlinear:
        matrix_magnitudes = matrix_magnitudes.mask(jacobian["nonlinear"])
        objective_magnitudes = objective_magnitudes.mask(objective["nonlinear"])

    lower, upper = variables["lower"], variables["upper"]
    counts = pd.Series(
        {
            "equations": len(equations),
            "nonlinear_equations": equations["nonlinear"].sum(),
            "variables": len(variables),
            "discrete_variables": (variables["type"] != "continuous").sum(),
            "fixed_variables": (lower == upper).sum(),
            "free_variables": ((lower == -np.inf) & (upper == np.inf)).sum(),
            "nonzeros": len(jacobian),
            "nonlinear_nonzeros": jacobian["nonlinear"].sum(),
            "objective_nonzeros": len(objective),
            "nonlinear_objective_nonzeros": objective["nonlinear"].sum(),
        }
    )

    values = {
        "matrix": matrix_magnitudes,
        "objective": objective_magnitudes,
        "rhs": _magnitudes(equations["rhs"]),
        "bounds": _magnitudes(pd.concat([lower, upper])),
        "row_scale": _magnitudes(row_scale),
    }
    ranges = pd.DataFrame(
        [(series.count(), series.min(), series.max()) for series in values.values()],
        index=list(values),
        columns=["count", "min", "max"],
    )

    return ModelStatistics(
        counts=counts,
        ranges=_add_ratio(ranges),
        symbols=_ranges_by_symbol(
            all_equations, all_variables, jacobian, matrix_magnitudes
        ),
        equations=_ranges_by_index(
            matrix_magnitudes, jacobian["equation_index"], equations
        ).assign(row_scale=row_scale),
        variables=_ranges_by_index(
            matrix_magnitudes, jacobian["variable_index"], variables
        ),
    )
