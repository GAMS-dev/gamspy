from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, cast

import pandas as pd

import gamspy.utils as utils
from gamspy import Model, ModelStatus, Sense
from gamspy._symbols import Equation, Parameter, Variable
from gamspy.exceptions import ValidationError

from ._payoff import compute_payoff_table
from ._savepoint import SavepointRecorder
from ._solve_helpers import level_of, sense_sign, solve_with_fallback, weighted_sum_expr
from .base import BaseAlgorithm, MultiObjectiveResult

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO

    from gamspy._multi_objective import Augmecon2Options, MultiObjectiveOptions
    from gamspy._symbols.implicits import ImplicitParameter

logger = logging.getLogger("MULTI-OBJECTIVE")

_INFEASIBLE_STATUSES = {
    ModelStatus.InfeasibleGlobal,
    ModelStatus.InfeasibleLocal,
    ModelStatus.InfeasibleIntermed,
    ModelStatus.IntegerInfeasible,
    ModelStatus.InfeasibleNoSolution,
}


class AUGMECON2(BaseAlgorithm):
    def run(
        self,
        method_options: Augmecon2Options,
        moo_options: MultiObjectiveOptions,
        solver: str | None = None,
        solver_options: dict | str | Path | None = None,
        output: TextIO | None = None,
    ) -> MultiObjectiveResult:
        gridpoints = method_options.gridpoints
        objectives = list(self.moo_model._objectives)

        recorder = SavepointRecorder(
            self.moo_model.container,
            enabled=moo_options.savepoint,
            debug=moo_options.debug,
            method="augmecon2",
        )

        payoff_result = compute_payoff_table(
            self.moo_model,
            moo_options,
            solver,
            solver_options,
            savepoint_recorder=recorder,
            output=output,
        )
        active_objectives = payoff_result.active_objectives
        minobj = payoff_result.minobj
        maxobj = payoff_result.maxobj

        raw_results = [list(row) for row in payoff_result.anchor_points]
        scratch_paths = list(payoff_result.anchor_savepoints)

        grid: dict[str, list[float]] | None = None
        skipped = len(active_objectives) < 2
        if skipped:
            logger.warning(
                "Fewer than 2 objectives are non-constant in the payoff table: "
                "skipping AUGMECON2 and returning the payoff table's points "
                "unfiltered."
            )
        else:
            range_ = payoff_result.range_
            equality_abs_tol = payoff_result.equality_abs_tol

            # The first objective is optimized directly; the rest become
            # epsilon-constraints walked over a grid (obj1/objm1
            # split - "first" means first in the order the user gave).
            obj1 = active_objectives[0]
            objm1 = active_objectives[1:]
            objm1_minobj = minobj[1:]
            objm1_maxobj = maxobj[1:]
            objm1_range = range_[1:]
            objm1_equality_abs_tol = equality_abs_tol[1:]
            n_objm1 = len(objm1)
            objm1_names = [obj.name for obj in objm1]

            container = self.moo_model.container
            sl = [
                Variable(
                    container,
                    utils._get_unique_name("sl"),
                    type="Positive",
                    records=0.0,
                )
                for _ in objm1
            ]
            rhs_params = [
                Parameter(container, utils._get_unique_name("rhs"), records=0.0)
                for _ in objm1
            ]

            constraints = []
            for k, obj in enumerate(objm1):
                eq = Equation(container, utils._get_unique_name("eps_eq"))
                eq[...] = obj.variable - sense_sign(obj) * sl[k] == rhs_params[k]
                constraints.append(eq)

            # We optimize the first objective function (obj1) and put the
            # others (objm1) as constraints - the second term is for
            # avoiding weakly efficient points.
            epsilon_weights = [
                1e-3 * (10 ** (-k)) / objm1_range[k] for k in range(n_objm1)
            ]
            augmented_expr = sense_sign(obj1) * obj1.variable + weighted_sum_expr(
                epsilon_weights, sl
            )

            model = Model(
                container=self.moo_model.container,
                name=utils._get_unique_name("augmecon2"),
                description=self.moo_model.description,
                problem=self.moo_model.problem,
                equations=self.moo_model._equations + constraints,
                sense=Sense.MAX,
                objective=augmented_expr,
            )

            # Grid: step size, RHS relaxation, and the RHS value at every
            # grid point for every epsilon-constrained objective. Step
            # size is each objective's payoff-table range divided by the
            # number of intervals (gridpoints - 1).
            step = [objm1_range[k] / (gridpoints - 1) for k in range(n_objm1)]
            for k in range(n_objm1):
                if step[k] < objm1_equality_abs_tol[k]:
                    raise ValidationError(
                        f"Intervals between grid points for objective "
                        f"{objm1_names[k]!r} are too small: {step[k]} < "
                        f"{objm1_equality_abs_tol[k]} (absolute equality "
                        f"tolerance). Consider reducing `gridpoints`."
                    )
            # Relax the RHS based on the step size.
            relax_rhs = [moo_options.bounds_rel_tol * step[k] for k in range(n_objm1)]

            # RHS per objective and grid point (0-indexed, 0..gridpoints-1):
            # walk from the worse end of the range down/up to the better
            # end as g increases, one step at a time.
            maxg_idx = gridpoints - 1
            gridrhs: list[list[float]] = []
            for k, obj in enumerate(objm1):
                sign = sense_sign(obj)
                worst = objm1_minobj[k] if sign == 1 else objm1_maxobj[k]
                gridrhs.append(
                    [
                        worst + sign * (g / maxg_idx * objm1_range[k] - relax_rhs[k])
                        for g in range(gridpoints)
                    ]
                )
            grid = dict(zip(objm1_names, gridrhs))

            # Initialize grid position: every epsilon-constrained
            # objective starts at its first (0-indexed) grid point.
            posg = [0] * n_objm1
            jump = [1] * n_objm1
            max_it = gridpoints**n_objm1
            logger.debug(
                f"Starting AUGMECON2 main loop (max {max_it} iterations over a "
                f"{gridpoints}-point grid on {n_objm1} epsilon-constrained "
                "objective(s))."
            )

            it = 0
            start_time = time.time()

            model.freeze(
                modifiables=cast("list[Parameter | ImplicitParameter]", rhs_params)
            )
            try:
                # Walk the grid points and take shortcuts if the model becomes
                # infeasible or if the calculated slack variables are greater
                # than the step size.
                while True:
                    it += 1
                    for k in range(n_objm1):
                        rhs_params[k].setRecords(gridrhs[k][posg[k]])
                    logger.debug(
                        f"AUGMECON2: iteration {it}, grid positions="
                        f"{[p + 1 for p in posg]} (out of {gridpoints})."
                    )
                    success = solve_with_fallback(
                        model,
                        solver,
                        solver_options,
                        moo_options.fallback_solver,
                        on_failure="skip",
                        context=f"eps-constraint iteration {it}",
                        debug=moo_options.debug,
                        output=output,
                    )

                    if not success:
                        status = (
                            f"solve_status={model.solve_status}, "
                            f"model_status={model.status}"
                        )
                        if model.status in _INFEASIBLE_STATUSES:
                            logger.debug(
                                f"AUGMECON2: iteration {it} infeasible ({status})."
                            )
                        else:
                            logger.warning(
                                f"No solver succeeded for eps-constraint iteration "
                                f"{it} ({status}). Continuing."
                            )
                        # If there is no optimal or integer solution, we want
                        # to skip all solves for more demanding values of
                        # rhs(objm1). Identify the first objm1 entry that's
                        # off its starting grid point (last_one).
                        last_one = next(
                            (k for k in range(n_objm1) if posg[k] > 0), None
                        )
                        skip_to = n_objm1 if last_one is None else last_one + 1
                        # For that objective and all before it, jump straight
                        # to the final grid point - the next iteration then
                        # rolls them back to their starting (0) grid point.
                        for k in range(skip_to):
                            posg[k] = maxg_idx
                        logger.debug(
                            "AUGMECON2: no solution found; skipping all more "
                            "demanding grid points for the affected objective(s)."
                        )
                    else:
                        current_vals = [level_of(obj.variable) for obj in objectives]
                        raw_results.append(current_vals)
                        scratch_paths.append(recorder.record_iteration(it))

                        # The jump is only calculated for the innermost
                        # epsilon-constrained objective (objm1[0]/sl[0]); every
                        # other objective's jump stays 1. Slack divided by that
                        # objective's step size gives how many grid points can
                        # be skipped (a slack larger than one step size means
                        # the next `jump` grid points would find that same
                        # solution again, just with a smaller reported slack).
                        jump = [1] * n_objm1
                        slack0 = level_of(sl[0])
                        # Round the slack first - a tiny negative value from
                        # solver noise would otherwise floor to -1 and stall
                        # the grid-walk in an infinite loop.
                        jump[0] = 1 + math.floor(round(slack0, 6) / step[0])
                        logger.debug(
                            f"AUGMECON2: slack of innermost epsilon-constraint "
                            f"({objm1_names[0]!r}): {slack0:.6f}. Jump: "
                            f"{jump[0]} (step size: {step[0]:.6f})."
                        )

                    # Proceed forward in the grid.
                    # Identify the first objective function of objm1 that has
                    # not reached the final grid point (first_off_max).
                    first_off_max = next(
                        (k for k in range(n_objm1) if posg[k] < maxg_idx), None
                    )
                    if first_off_max is not None:
                        # Move that objective function to the next grid
                        # considering the jump or the final grid if the jump
                        # exceeds the maximum grid point.
                        posg[first_off_max] = min(
                            posg[first_off_max] + jump[first_off_max], maxg_idx
                        )
                        # Move every objective before it back to its starting
                        # (0) grid point.
                        for k in range(first_off_max):
                            posg[k] = 0

                    # Terminate if all objectives reached the final grid point.
                    if first_off_max is None:
                        break
            finally:
                model.unfreeze()
            logger.debug(
                f"AUGMECON2 stopped: final grid point reached. Total "
                f"iterations: {it}. Elapsed time: "
                f"{time.time() - start_time:.3f}s."
            )

        pareto_points, kept_paths, _ = self._sort_and_filter(
            raw_results,
            scratch_paths,
            filter_efficient=moo_options.filter_efficient and not skipped,
            equality_rel_tol=moo_options.equality_rel_tol,
        )

        savepoints = recorder.finalize(
            kept_paths, moo_options.savepoint_dir, moo_options.savepoint_filename
        )

        columns = [obj.name for obj in objectives]
        return MultiObjectiveResult(
            pd.DataFrame(pareto_points, columns=columns),
            grid=grid,
            savepoints=savepoints,
        )
