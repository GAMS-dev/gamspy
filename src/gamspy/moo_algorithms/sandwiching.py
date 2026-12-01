from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, cast

import pandas as pd

from gamspy._model import Problem
from gamspy.exceptions import ValidationError

from ._payoff import compute_payoff_table
from ._sandwiching import InnerApproximation, build_ops_model, build_weighted_sum_model
from ._savepoint import SavepointRecorder
from ._solve_helpers import level_of, sense_sign, solve_with_fallback
from .base import BaseAlgorithm, MultiObjectiveResult

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO

    from gamspy._multi_objective import MultiObjectiveOptions, SandwichingOptions
    from gamspy._symbols import Parameter
    from gamspy._symbols.implicits import ImplicitParameter

    from ._sandwiching import PointData

logger = logging.getLogger("MULTI-OBJECTIVE")


class Sandwiching(BaseAlgorithm):
    # This implementation is based on Koenen et al. (2023).
    def run(
        self,
        method_options: SandwichingOptions,
        moo_options: MultiObjectiveOptions,
        solver: str | None = None,
        solver_options: dict | str | Path | None = None,
        output: TextIO | None = None,
    ) -> MultiObjectiveResult:
        if self.moo_model.problem not in (Problem.LP, Problem.RMIP):
            raise ValidationError(
                'method="sandwiching" only supports problem="LP" or "RMIP", '
                f"got {self.moo_model.problem!s}."
            )

        objectives = list(self.moo_model._objectives)

        recorder = SavepointRecorder(
            self.moo_model.container,
            enabled=moo_options.savepoint,
            debug=moo_options.debug,
            method="sandwiching",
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
        n_active = len(active_objectives)
        minobj = payoff_result.minobj
        maxobj = payoff_result.maxobj
        range_ = payoff_result.range_

        if n_active < 2:
            logger.warning(
                "Fewer than 2 objectives are non-constant in the payoff table: "
                "skipping Sandwiching and returning the payoff table's points "
                "unfiltered."
            )
            raw_results = [list(row) for row in payoff_result.anchor_points]
            scratch_paths = list(payoff_result.anchor_savepoints)
            facets: list[tuple[int, ...]] | None = None
        else:
            logger.debug("Solve using Sandwiching method.")

            # weighted-sum model
            ws_model, weights, scaled_objv, ws_objv = build_weighted_sum_model(
                self.moo_model, active_objectives, minobj, maxobj, range_
            )

            # OPS-distance model
            ops_model, ops_normal, ops_weights, ops_beta, ws_y_var = build_ops_model(
                self.moo_model, active_objectives
            )
            ops_modifiables = (
                ops_normal + [p for row in ops_weights for p in row] + ops_beta
            )

            ws_model.freeze(
                modifiables=cast("list[Parameter | ImplicitParameter]", weights)
            )
            ops_model.freeze(
                modifiables=cast("list[Parameter | ImplicitParameter]", ops_modifiables)
            )

            try:
                logger.debug("Starting initialization of the Sandwiching method.")

                # anchor points: get initial pareto points from payoff table
                # only for active objectives
                active_anchors = [
                    tuple(payoff_result.anchor_points[idx])
                    for idx in payoff_result.active_indices
                ]

                # pseudo-nadir point
                initial_points = [
                    *active_anchors,
                    tuple(payoff_result.full_pseudo_nadir),
                ]

                # scale initial points
                scaled_initial_points = [
                    tuple(
                        sense_sign(obj)
                        * (p[payoff_result.active_indices[j]] - minobj[j])
                        / range_[j]
                        for j, obj in enumerate(active_objectives)
                    )
                    for p in initial_points
                ]

                # scale equality_abs_tol
                equality_abs_tol_scaled = [
                    t / r for t, r in zip(payoff_result.equality_abs_tol, range_)
                ]

                # initial weights and beta are set to zero since the initial
                # bounding box of the OPS is already included in the OPS model
                initial_points_dict: dict[tuple[float, ...], PointData] = {}
                for i, p in enumerate(scaled_initial_points):
                    # savepoint file name of anchor points; None for the
                    # pseudo-nadir (i == n_active) or when savepoints are off.
                    savepoint = (
                        payoff_result.anchor_savepoints[payoff_result.active_indices[i]]
                        if moo_options.savepoint and i < n_active
                        else None
                    )
                    initial_points_dict[p] = {
                        "weights": (0.0,) * n_active,
                        "beta": 0.0,
                        "unscaled": initial_points[i],
                        "savepoint": savepoint,
                    }

                ips = InnerApproximation(
                    ops_normal,
                    ops_weights,
                    ops_beta,
                    initial_points_dict,
                    ops_model=ops_model,
                    ws_y_var=ws_y_var,
                    solver=solver,
                    solver_options=solver_options,
                    output=output,
                    debug=moo_options.debug,
                    equality_abs_tol_scaled=equality_abs_tol_scaled,
                )

                # get the upper bound on the approximation error
                current_vertices, initial_maximum_error = ips.select_next_hyperplane()
                initial_maximum_error = max(initial_maximum_error, 1e-9)
                maximum_error = initial_maximum_error
                it = 0

                if moo_options.debug > 0:
                    logger.debug(f"Initial hyperplanes: {ips.hyperplanes}")

                gap_option = method_options.gap
                time_limit = method_options.time_limit
                start_time = time.time()
                elapsed_time = 0.0

                logger.debug("Starting main part of the Sandwiching method.")
                while (
                    maximum_error / initial_maximum_error > gap_option
                    and elapsed_time < time_limit
                ):
                    # STEP 1: Expand the IPS based on its distance to the OPS.
                    it += 1
                    logger.debug(f"Starting iteration {it} of the Sandwiching method.")

                    # solve with weights of selected hyperplane
                    current_weights = ips.hyperplanes[current_vertices]["normal"]
                    ips.used_weights.add(current_weights)
                    for i in range(n_active):
                        weights[i].setRecords(current_weights[i])
                    logger.debug(f"Weights: {current_weights}.")

                    solve_with_fallback(
                        ws_model,
                        solver,
                        solver_options,
                        moo_options.fallback_solver,
                        on_failure="raise",
                        context=f"sandwiching iteration {it}",
                        debug=moo_options.debug,
                        output=output,
                    )

                    new_point = tuple(level_of(v) for v in scaled_objv)

                    if not ips.is_new_point(new_point):
                        # No new point, set error of IPS hyperplane to 0
                        logger.debug("No new point, set error of IPS hyperplane to 0.")
                        ips.hyperplanes[current_vertices]["error"] = 0.0
                    else:
                        # NEW point, update IPS
                        logger.debug(f"NEW point {new_point}, update IPS.")
                        savepoint = recorder.record_iteration(it)
                        beta_val = level_of(ws_objv)
                        unscaled = tuple(level_of(obj.variable) for obj in objectives)
                        ips.add_point(
                            new_point, current_weights, beta_val, unscaled, savepoint
                        )
                        ips.update()

                    # select next hyperplane
                    current_vertices, maximum_error = ips.select_next_hyperplane()

                    if moo_options.debug > 0:
                        current_relevant_hyperplanes = [
                            (k, v) for k, v in ips.hyperplanes.items() if v["error"] > 0
                        ]
                        logger.debug(
                            f"Current (relevant) hyperplanes: {current_relevant_hyperplanes}"
                        )

                    elapsed_time = time.time() - start_time
                    logger.debug(
                        f"Elapsed time (Sandwiching): {round(elapsed_time, 3)}."
                    )
                    logger.debug(
                        f"Current gap: {maximum_error / initial_maximum_error}."
                    )
            finally:
                ws_model.unfreeze()
                ops_model.unfreeze()
            logger.debug(
                "Sandwiching method stopped: Time limit exceeded or gap reached."
            )
            logger.debug(f"Total number of iterations: {it}.")

            raw_results, scratch_paths, facets = ips.return_pareto_points(n_active)

        # Sandwiching's own hyperplane selection is its filtering step.
        pareto_points, kept_paths, sort_indices = self._sort_and_filter(
            raw_results,
            scratch_paths,
            filter_efficient=False,
            equality_rel_tol=moo_options.equality_rel_tol,
        )

        savepoints = recorder.finalize(
            kept_paths, moo_options.savepoint_dir, moo_options.savepoint_filename
        )

        columns = [obj.name for obj in objectives]
        remapped_facets = None
        if facets is not None:
            # facet indices are into raw_results' original order; remap them
            # to the final (sorted) row positions - safe because no rows are
            # filtered out above
            new_position_of = {raw: new for new, raw in enumerate(sort_indices)}
            remapped_facets = [
                tuple(new_position_of[v] for v in facet) for facet in facets
            ]
        return MultiObjectiveResult(
            pareto_points=pd.DataFrame(pareto_points, columns=columns),
            facets=remapped_facets,
            savepoints=savepoints,
        )
