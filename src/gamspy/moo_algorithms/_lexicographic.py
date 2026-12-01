from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import gamspy.utils as utils
from gamspy import Model, Sense
from gamspy._symbols import Parameter

from ._solve_helpers import level_of, sense_sign, solve_with_fallback, weighted_sum_expr

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO

    from gamspy._multi_objective import (
        MultiObjectiveModel,
        MultiObjectiveOptions,
        _ResolvedObjective,
    )
    from gamspy._symbols.implicits import ImplicitParameter

logger = logging.getLogger("MULTI-OBJECTIVE")


def _epsilon_for(value: float) -> float:
    abs_value = abs(value)
    if abs_value >= 1:
        return 0.0
    if abs_value >= 1e-6:
        return 10 ** (-7 - math.floor(math.log10(abs_value)))
    return 0.1


def build_weighted_sum_model(
    moo_model: MultiObjectiveModel,
) -> tuple[Model, list[Parameter], list[ImplicitParameter]]:
    """
    Builds the shared weighted-sum model used for a lexicographic chain: one
    `activeobj` flag Parameter per objective (all 0 except the one currently
    being optimized), a `Model` maximizing `sum(activeobj[i] * sign[i] *
    objective[i])`, and the `.lo`/`.up` of every objective variable (the
    "bound_modifiables" a caller freezes alongside `activeobj` so they can be
    relaxed/fixed per step without rebuilding the model).

    Returns `(payoff_model, activeobj, bound_modifiables)`. The caller is
    responsible for `payoff_model.freeze(modifiables=activeobj +
    bound_modifiables)` (and the matching `unfreeze()`) - this function only
    builds the model, since callers differ on how many chains they reuse it
    for (the payoff table freezes once for `n` anchors; a standalone
    lexicographic solve freezes once for its one chain).
    """
    objectives = list(moo_model._objectives)
    n = len(objectives)

    activeobj = [
        Parameter(moo_model.container, utils._get_unique_name("activeobj"), records=0.0)
        for _ in range(n)
    ]
    signed_vars = [sense_sign(obj) * obj.variable for obj in objectives]
    objective_expr = weighted_sum_expr(activeobj, signed_vars)

    payoff_model = Model(
        container=moo_model.container,
        name=utils._get_unique_name("payoff"),
        description=moo_model.description,
        problem=moo_model.problem,
        equations=moo_model._equations,
        sense=Sense.MAX,
        objective=objective_expr,
    )

    bound_modifiables: list[ImplicitParameter] = []
    for obj in objectives:
        bound_modifiables.append(obj.variable.lo)
        bound_modifiables.append(obj.variable.up)

    return payoff_model, activeobj, bound_modifiables


def release_objective_bounds(objectives: list[_ResolvedObjective]) -> None:
    """Frees every internal objective variable again."""
    for obj in objectives:
        obj.variable.lo = obj.variable._default_records["lower"]
        obj.variable.up = obj.variable._default_records["upper"]


def solve_lexicographic_chain(
    payoff_model: Model,
    activeobj: list[Parameter],
    objectives: list[_ResolvedObjective],
    order: list[int],
    moo_options: MultiObjectiveOptions,
    solver: str | None,
    solver_options: dict | str | Path | None,
    output: TextIO | None,
    context: str,
) -> tuple[float, list[float]]:
    """
    Solves `payoff_model` once per index in `order`: optimizes that
    objective, then fixes its achieved value (relaxed by
    `moo_options.bounds_rel_tol`) before moving to the next index, so every
    later solve in the chain treats it as effectively constant - the
    standard lexicographic optimization procedure.

    `activeobj` must already be all-zero and the objective variables'
    bounds already at their natural (unfixed) values before this is
    called. Neither is reset at the end: the last chain step's objective is
    left with `activeobj` at 1 and no bound relaxation applied to it (there
    being no next step to protect it from) - exactly as a caller woven
    around multiple chains (e.g. the payoff table, between anchors) expects,
    so it can read/record that final state (e.g. into a savepoint) before
    releasing bounds and resetting `activeobj` itself ahead of the next
    chain, or as final cleanup after the last one.

    Returns `(optimum, point)`:
    - `optimum`: the first objective's value right after it was optimized,
      i.e. its single-objective optimum.
    - `point`: the chain's solution, one value per objective, indexed by its
      position in `objectives` (not in `order`).
    """
    n = len(order)
    optimum = float("nan")

    prev_idx = None
    for step, current_idx in enumerate(order):
        current = objectives[current_idx]

        if prev_idx is not None:
            activeobj[prev_idx].setRecords(0.0)
        activeobj[current_idx].setRecords(1.0)
        prev_idx = current_idx

        logger.debug(f"{context}: calculating value for objective={current.name!r}.")
        hint = (
            "In case of numerical difficulties, consider increasing "
            "bounds_rel_tol or providing fallback_solver."
            if step > 0
            else (
                "Consider solving a single-objective model optimizing "
                f"{current.name!r} to debug potential issues."
            )
        )
        solve_with_fallback(
            payoff_model,
            solver,
            solver_options,
            moo_options.fallback_solver,
            on_failure="raise",
            context=f"{context}, optimizing={current.name}",
            debug=moo_options.debug,
            output=output,
            hint=hint,
        )

        value = level_of(current.variable)
        if step == 0:
            optimum = value

        if step < n - 1:
            eps = _epsilon_for(value)
            relax = moo_options.bounds_rel_tol * (abs(value) + eps)
            if current.sense == Sense.MAX:
                current.variable.lo = value - relax
                logger.debug(
                    f"{context}: lower bound of objective "
                    f"{current.name!r} set to {value - relax:.6f}."
                )
            else:
                current.variable.up = value + relax
                logger.debug(
                    f"{context}: upper bound of objective "
                    f"{current.name!r} set to {value + relax:.6f}."
                )

    return optimum, [level_of(obj.variable) for obj in objectives]
