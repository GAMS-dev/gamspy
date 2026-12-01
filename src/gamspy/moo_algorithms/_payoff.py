from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from gamspy import Sense
from gamspy.exceptions import ValidationError

from ._lexicographic import (
    build_weighted_sum_model,
    release_objective_bounds,
    solve_lexicographic_chain,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO

    from gamspy._multi_objective import (
        MultiObjectiveModel,
        MultiObjectiveOptions,
        _ResolvedObjective,
    )

    from ._savepoint import SavepointRecorder

logger = logging.getLogger("MULTI-OBJECTIVE")


@dataclass
class PayoffResult:
    """
    Result of `compute_payoff_table`.

    Full width (one row/entry per objective given to the model):
    - `anchor_points`: the solution of each anchor's chain, matching
      `anchor_savepoints`.
    - `full_minobj`/`full_maxobj`: min/max per objective over the anchor
      points and its single-objective optimum.
    - `full_pseudo_nadir`: each objective's worst value (`maxobj` for MIN,
      `minobj` for MAX).

    Active only (objectives whose min != max; the others are dropped):
    - `active_objectives`, with `active_indices` giving their positions in
      the full-width lists.
    - `minobj`/`maxobj`/`range_`/`equality_abs_tol`: for scaling and grids.
    """

    active_objectives: list[_ResolvedObjective]
    active_indices: list[int] = field(default_factory=list)
    anchor_savepoints: list[Path | None] = field(default_factory=list)
    anchor_points: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    minobj: list[float] = field(default_factory=list)
    maxobj: list[float] = field(default_factory=list)
    range_: list[float] = field(default_factory=list)
    equality_abs_tol: list[float] = field(default_factory=list)
    full_minobj: list[float] = field(default_factory=list)
    full_maxobj: list[float] = field(default_factory=list)
    full_pseudo_nadir: list[float] = field(default_factory=list)


def compute_payoff_table(
    moo_model: MultiObjectiveModel,
    moo_options: MultiObjectiveOptions,
    solver: str | None,
    solver_options: dict | str | Path | None,
    savepoint_recorder: SavepointRecorder | None = None,
    output: TextIO | None = None,
) -> PayoffResult:
    """
    Computes the payoff table via lexicographic optimization: for each
    objective in turn ("anchor"), optimize every objective once, each time
    fixing the previously-optimized ones at their achieved value (relaxed by
    `moo_options.bounds_rel_tol`). Row `i` belongs to the chain that
    optimizes objective `i` first. Used by any method that needs
    per-objective min/max/range (e.g. Random Weighting's scaled weighted-sum,
    or exposed directly by `method="payoff"`).

    The solves use `moo_options.initial_solver_options`, falling back to
    `solver_options` when it is not set.
    """
    if moo_options.initial_solver_options is not None:
        solver_options = moo_options.initial_solver_options

    objectives = list(moo_model._objectives)
    n = len(objectives)
    names = [obj.name for obj in objectives]

    payoff_model, activeobj, bound_modifiables = build_weighted_sum_model(moo_model)
    payoff_model.freeze(modifiables=activeobj + bound_modifiables)

    logger.debug(f"Starting payoff table calculation ({n} anchors).")
    start_time = time.time()

    optima = [float("nan")] * n
    anchor_points = np.full((n, n), np.nan)
    anchor_savepoints: list[Path | None] = []
    try:
        for anchor_idx in range(n):
            logger.debug(
                f"Payoff table: starting anchor {anchor_idx + 1}/{n} "
                f"({names[anchor_idx]})."
            )
            release_objective_bounds(objectives)
            for i in range(n):
                activeobj[i].setRecords(0.0)

            order = [(anchor_idx + step) % n for step in range(n)]
            optima[anchor_idx], anchor_points[anchor_idx, :] = (
                solve_lexicographic_chain(
                    payoff_model,
                    activeobj,
                    objectives,
                    order,
                    moo_options,
                    solver,
                    solver_options,
                    output,
                    context=f"payoff table (anchor={names[anchor_idx]})",
                )
            )

            if savepoint_recorder is not None:
                # 1-indexed, matching the debug log above (anchor_idx + 1) and
                # Random Weighting's 1-indexed iteration labels.
                anchor_savepoints.append(
                    savepoint_recorder.record_iteration(f"payoff_{anchor_idx + 1}")
                )
            else:
                anchor_savepoints.append(None)
    finally:
        release_objective_bounds(objectives)
        payoff_model.unfreeze()

    logger.debug(
        f"Completed payoff table calculation in {time.time() - start_time:.3f}s."
    )

    # Each objective's range spans its single-objective optimum and the
    # anchor points, so it contains the true optimum and every start point.
    values = np.vstack([anchor_points, optima])
    minobj = [float(v) for v in values.min(axis=0)]
    maxobj = [float(v) for v in values.max(axis=0)]

    equality_abs_tol = [
        max(moo_options.equality_rel_tol * max(abs(minobj[i]), abs(maxobj[i])), 1e-6)
        for i in range(n)
    ]

    # Sanity check: no payoff value should ever beat the objective's
    # single-objective optimum - if it does (beyond tolerance), something is
    # numerically off.
    for i in range(n):
        tol = equality_abs_tol[i]
        if objectives[i].sense == Sense.MAX and maxobj[i] > optima[i] + tol:
            logger.warning(
                f"Payoff table values for objective {names[i]!r} are higher "
                f"than the expected maximum ({optima[i]})."
            )
        elif objectives[i].sense == Sense.MIN and minobj[i] < optima[i] - tol:
            logger.warning(
                f"Payoff table values for objective {names[i]!r} are lower "
                f"than the expected minimum ({optima[i]})."
            )

    active_objectives: list[_ResolvedObjective] = []
    active_indices: list[int] = []
    for i, obj in enumerate(objectives):
        if n > 1 and abs(maxobj[i] - minobj[i]) < equality_abs_tol[i]:
            logger.warning(
                f"Objective {names[i]!r} is constant in the payoff table "
                f"(min: {minobj[i]}, max: {maxobj[i]}), so there is no "
                "trade-off to explore for it."
            )
        elif minobj[i] > maxobj[i]:
            raise ValidationError(
                f"Payoff table min > max for objective {names[i]!r} "
                f"({minobj[i]} > {maxobj[i]})."
            )
        else:
            active_objectives.append(obj)
            active_indices.append(i)

    full_pseudo_nadir = [
        maxobj[i] if obj.sense == Sense.MIN else minobj[i]
        for i, obj in enumerate(objectives)
    ]

    return PayoffResult(
        active_objectives=active_objectives,
        active_indices=active_indices,
        anchor_savepoints=anchor_savepoints,
        anchor_points=anchor_points,
        minobj=[minobj[i] for i in active_indices],
        maxobj=[maxobj[i] for i in active_indices],
        range_=[maxobj[i] - minobj[i] for i in active_indices],
        equality_abs_tol=[equality_abs_tol[i] for i in active_indices],
        full_minobj=minobj,
        full_maxobj=maxobj,
        full_pseudo_nadir=full_pseudo_nadir,
    )
