from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ._payoff import compute_payoff_table
from ._savepoint import SavepointRecorder
from .base import BaseAlgorithm, MultiObjectiveResult

if TYPE_CHECKING:
    from typing import TextIO

    from gamspy._multi_objective import MultiObjectiveOptions


class Payoff(BaseAlgorithm):
    def run(
        self,
        method_options: None,
        moo_options: "MultiObjectiveOptions",
        solver: str | None = None,
        solver_options: dict | str | Path | None = None,
        output: "TextIO | None" = None,
    ) -> MultiObjectiveResult:
        recorder = SavepointRecorder(
            self.moo_model.container,
            enabled=moo_options.savepoint,
            debug=moo_options.debug,
            method="payoff",
        )

        result = compute_payoff_table(
            self.moo_model,
            moo_options,
            solver,
            solver_options,
            savepoint_recorder=recorder,
            output=output,
        )

        savepoints = recorder.finalize(
            result.anchor_savepoints,
            moo_options.savepoint_dir,
            moo_options.savepoint_filename,
        )

        names = [obj.name for obj in self.moo_model._objectives]

        # Rows 0..n-1 are the anchor points, index-aligned (in order) with
        # the n savepoint files above.
        matrix_df = pd.DataFrame(result.anchor_points, index=names, columns=names)
        return MultiObjectiveResult(
            pareto_points=matrix_df,
            min=pd.Series(result.full_minobj, index=names, name="min"),
            max=pd.Series(result.full_maxobj, index=names, name="max"),
            savepoints=savepoints,
        )
