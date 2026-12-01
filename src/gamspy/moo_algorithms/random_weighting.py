import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

import gamspy.utils as utils
from gamspy import Model, Sense
from gamspy._symbols import Parameter

from ._payoff import compute_payoff_table
from ._savepoint import SavepointRecorder
from ._solve_helpers import level_of, sense_sign, solve_with_fallback, weighted_sum_expr
from .base import BaseAlgorithm, MultiObjectiveResult

if TYPE_CHECKING:
    from typing import TextIO

    from gamspy._multi_objective import MultiObjectiveOptions, RandomWeightingOptions
    from gamspy._symbols.implicits import ImplicitParameter

logger = logging.getLogger("MULTI-OBJECTIVE")


class RandomWeighting(BaseAlgorithm):
    def run(
        self,
        method_options: "RandomWeightingOptions",
        moo_options: "MultiObjectiveOptions",
        solver: str | None = None,
        solver_options: dict | str | Path | None = None,
        output: "TextIO | None" = None,
    ) -> MultiObjectiveResult:
        iterations = method_options.iterations
        time_limit = method_options.time_limit
        seed = method_options.seed

        recorder = SavepointRecorder(
            self.moo_model.container,
            enabled=moo_options.savepoint,
            debug=moo_options.debug,
            method="randomweighting",
        )

        payoff_result = compute_payoff_table(
            self.moo_model,
            moo_options,
            solver,
            solver_options,
            savepoint_recorder=recorder,
            output=output,
        )

        objectives = list(self.moo_model._objectives)
        active = payoff_result.active_objectives
        num_objs = len(active)

        raw_results = [list(row) for row in payoff_result.anchor_points]
        scratch_paths = list(payoff_result.anchor_savepoints)

        skipped = num_objs < 2
        if skipped:
            logger.warning(
                "Fewer than 2 objectives are non-constant in the payoff table: "
                "skipping Random Weighting and returning the payoff table's "
                "points unfiltered."
            )
        else:
            # Scalar weight parameter per (active) objective
            weights = [
                Parameter(
                    self.moo_model.container,
                    utils._get_unique_name("weights"),
                    records=1.0,
                )
                for _ in range(num_objs)
            ]

            # Normalized (min/max-scaled) weighted-sum; each term
            # is 0 at that objective's utopia value and grows toward the sign
            # of "worse" as it degrades, scaled by its own payoff-table range
            # - so objectives with very different natural magnitudes don't
            # dominate the sum just by being numerically larger.
            terms = [
                sense_sign(obj)
                * (payoff_result.minobj[i] - obj.variable)
                / payoff_result.range_[i]
                for i, obj in enumerate(active)
            ]
            weighted_sum = weighted_sum_expr(weights, terms)

            model = Model(
                container=self.moo_model.container,
                name=utils._get_unique_name("randomweighting"),
                description=self.moo_model.description,
                problem=self.moo_model.problem,
                equations=self.moo_model._equations,
                sense=Sense.MIN,
                objective=weighted_sum,
            )
            model.freeze(
                modifiables=cast("list[Parameter | ImplicitParameter]", weights),
            )

            logger.debug(
                f"Starting Random Weighting main loop (iterations={iterations}, "
                f"time_limit={time_limit}s)."
            )
            # A local generator, so the user's global NumPy RNG is untouched.
            rng = np.random.RandomState(seed)
            it = 0
            start_time = time.time()

            try:
                while it < iterations and (time.time() - start_time) < time_limit:
                    it += 1

                    new_weights = rng.uniform(1e-6, 1, num_objs)
                    new_weights /= new_weights.sum()
                    for i, w in enumerate(weights):
                        w.setRecords(new_weights[i])

                    logger.debug(
                        f"Random Weighting: iteration {it}, "
                        f"weights={np.round(new_weights, 4).tolist()}."
                    )
                    success = solve_with_fallback(
                        model,
                        solver,
                        solver_options,
                        moo_options.fallback_solver,
                        on_failure="skip",
                        context=f"random weighting iteration {it}",
                        debug=moo_options.debug,
                        output=output,
                    )

                    if success:
                        current_vals = [level_of(obj.variable) for obj in objectives]
                        raw_results.append(current_vals)
                        scratch_paths.append(recorder.record_iteration(it))
                    else:
                        logger.warning(
                            f"No solver succeeded for random weighting iteration "
                            f"{it} (solve_status={model.solve_status}, "
                            f"model_status={model.status}). Continuing."
                        )
            finally:
                model.unfreeze()
            logger.debug(
                f"Random Weighting stopped: time limit or iteration limit "
                f"exceeded. Total iterations: {it}. Elapsed time: "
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
            pd.DataFrame(pareto_points, columns=columns), savepoints=savepoints
        )
