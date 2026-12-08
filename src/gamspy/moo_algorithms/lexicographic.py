import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ._lexicographic import (
    build_weighted_sum_model,
    release_objective_bounds,
    solve_lexicographic_chain,
)
from ._savepoint import SavepointRecorder
from .base import BaseAlgorithm, MultiObjectiveResult

if TYPE_CHECKING:
    from typing import TextIO

    from gamspy._multi_objective import MultiObjectiveOptions

logger = logging.getLogger("MULTI-OBJECTIVE")


class Lexicographic(BaseAlgorithm):
    def run(
        self,
        method_options: None,
        moo_options: "MultiObjectiveOptions",
        solver: str | None = None,
        solver_options: dict | str | Path | None = None,
        output: "TextIO | None" = None,
    ) -> MultiObjectiveResult:
        if moo_options.initial_solver_options is not None:
            solver_options = moo_options.initial_solver_options

        objectives = list(self.moo_model._objectives)
        order = list(range(len(objectives)))
        names = [obj.name for obj in objectives]

        recorder = SavepointRecorder(
            self.moo_model.container,
            enabled=moo_options.savepoint,
            debug=moo_options.debug,
            method="lexicographic",
        )

        payoff_model, activeobj, bound_modifiables = build_weighted_sum_model(
            self.moo_model
        )
        payoff_model.freeze(modifiables=activeobj + bound_modifiables)
        try:
            _, row = solve_lexicographic_chain(
                payoff_model,
                activeobj,
                objectives,
                order,
                moo_options,
                solver,
                solver_options,
                output,
                context="lexicographic",
            )
            savepoint_path = recorder.record_iteration(1)
        finally:
            release_objective_bounds(objectives)
            payoff_model.unfreeze()

        savepoints = recorder.finalize(
            [savepoint_path],
            moo_options.savepoint_dir,
            moo_options.savepoint_filename,
        )

        return MultiObjectiveResult(
            pd.DataFrame([row], columns=names), savepoints=savepoints
        )
