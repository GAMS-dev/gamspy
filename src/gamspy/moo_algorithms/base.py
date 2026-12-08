from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from typing import TextIO

    import numpy.typing as npt
    import pandas as pd

    from gamspy._multi_objective import (
        MethodOptions,
        MultiObjectiveModel,
        MultiObjectiveOptions,
        _ResolvedObjective,
    )

from gamspy import Sense

logger = logging.getLogger("MULTI-OBJECTIVE")


@dataclass
class MultiObjectiveResult:
    """
    Result of :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>`.

    Attributes
    ----------
    pareto_points : pd.DataFrame
        One column per objective and one row per Pareto point, sorted by the
        first objective from best to worst (ties by the second, and so on).
        For `"payoff"`, one row per anchor point.
    min : pd.Series, optional
        Only for `"payoff"`: each objective's minimum over the anchor points
        and its single-objective optimum.
    max : pd.Series, optional
        Only for `"payoff"`: each objective's maximum over the anchor points
        and its single-objective optimum.
    facets : list[tuple[int, ...]], optional
        Only for `"sandwiching"`, unless it was skipped (see `method` in
        :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>`). Each facet is a tuple of row indices
        into `pareto_points` (an edge for 2 objectives, a triangle for 3, and
        so on).
    grid : dict[str, list[float]], optional
        Only for `"augmecon2"`, unless it was skipped (see `method` in
        :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>`). For each objective used as a
        constraint, the right-hand side values of its grid points.
    savepoints : list[Path], optional
        Only with `savepoint=True` (see
        :meth:`MultiObjectiveOptions <gamspy.MultiObjectiveOptions>`): the
        absolute path of the savepoint file of each row of `pareto_points`,
        in row order.
    """

    pareto_points: pd.DataFrame
    min: pd.Series | None = None
    max: pd.Series | None = None
    facets: list[tuple[int, ...]] | None = None
    grid: dict[str, list[float]] | None = None
    savepoints: list[Path] | None = None


class BaseAlgorithm(ABC):
    def __init__(self, moo_model: MultiObjectiveModel) -> None:
        self.moo_model = moo_model

    @abstractmethod
    def run(
        self,
        method_options: MethodOptions | None,
        moo_options: MultiObjectiveOptions,
        solver: str | None = None,
        solver_options: dict | str | Path | None = None,
        output: TextIO | None = None,
    ) -> MultiObjectiveResult:
        """Every algorithm must implement this method."""

    def _is_pareto_efficient(
        self, points: np.ndarray, equality_rel_tol: float
    ) -> np.ndarray:
        """
        Returns a boolean mask of which rows in `points` (minimization form,
        best-first sorted) are Pareto-efficient: a row is dominated once an
        earlier row is at least as good, within tolerance, on every objective.
        """
        n_points = points.shape[0]

        # Tolerance for filtering based on equality_rel_tol and min/max objective values
        mins = np.amin(points, axis=0)
        maxs = np.amax(points, axis=0)
        filter_abs_tol = np.maximum(
            equality_rel_tol * np.maximum(np.abs(mins), np.abs(maxs)), 1e-6
        )

        efficient_indices = np.arange(n_points)
        current_point_index = (
            0  # Current point index: check if current point dominates other points
        )

        while current_point_index < len(points):
            # True: If any objective of a point < objective of the current point,
            # the point is nondominated by the current point;
            # False: If all objectives of a point >= objectives of the current point,
            # the point is dominated by the current point (it is not strictly better on at least one objective)

            nondominated_mask = np.any(
                points - points[current_point_index] < -filter_abs_tol, axis=1
            )
            nondominated_mask[current_point_index] = True  # Keep current point
            efficient_indices = efficient_indices[
                nondominated_mask
            ]  # Keep only nondominated points
            points = points[nondominated_mask]  # Keep only nondominated points
            # Select the next index relative to the filtered points
            current_point_index = (
                int(np.sum(nondominated_mask[:current_point_index])) + 1
            )

        is_efficient_mask = np.zeros(n_points, dtype=bool)
        is_efficient_mask[efficient_indices] = True
        return is_efficient_mask

    def _eval_array(
        self, points_array: np.ndarray, objectives: Sequence[_ResolvedObjective]
    ) -> np.ndarray:
        """Sign-flips MAX-sense columns so every column reads as minimization form."""
        eval_array = np.copy(points_array)
        for i, obj in enumerate(objectives):
            if obj.sense == Sense.MAX:
                eval_array[:, i] = -eval_array[:, i]
        return eval_array

    def _sort_pareto_points(
        self, points: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """
        Sorts `points` best-first, objective by objective as tiebreakers:
        higher first for MAX, lower first for MIN. Always applied,
        independent of dominance filtering.

        Returns `(sorted_points, sorted_eval_array, sort_indices)`: the
        reordered points; the same rows in minimization form (see
        `_eval_array`), ready for `_filter_pareto_efficient`; and each
        point's index in the original `points`, for reordering a parallel
        list the same way.
        """
        objectives = self.moo_model._objectives

        points_array = np.array(points, dtype=float)
        logger.debug(f"Sorting {len(points_array)} Pareto points.")
        if points_array.size == 0:
            empty = points_array.reshape(0, len(objectives))
            return empty, empty, []

        eval_array = self._eval_array(points_array, objectives)
        sort_indices = np.lexsort(eval_array[:, ::-1].T)
        sorted_array = points_array[sort_indices]
        sorted_eval_array = eval_array[sort_indices]
        return sorted_array, sorted_eval_array, sort_indices.tolist()

    def _filter_pareto_efficient(
        self,
        sorted_points: np.ndarray,
        sorted_eval_array: np.ndarray,
        *,
        equality_rel_tol: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Drops dominated points from `sorted_points`, an already best-first-
        sorted array (see `_sort_pareto_points`, which also produces the
        matching `sorted_eval_array`).

        Returns `(pareto_points, keep_mask)`: the surviving points, and a
        boolean mask for filtering a parallel list the same way.
        """
        if sorted_points.size == 0:
            return sorted_points, np.zeros(0, dtype=bool)

        logger.debug("Removing dominated Pareto points.")
        keep_mask = self._is_pareto_efficient(sorted_eval_array, equality_rel_tol)
        pareto_points = sorted_points[keep_mask]
        logger.debug(
            f"Number of efficient Pareto points: {len(pareto_points)} "
            f"(of {len(sorted_points)})."
        )
        return pareto_points, keep_mask

    def _sort_and_filter(
        self,
        raw_points: npt.ArrayLike,
        scratch_paths: list[Path | None],
        *,
        filter_efficient: bool,
        equality_rel_tol: float,
    ) -> tuple[np.ndarray, list[Path | None], list[int]]:
        """
        Sorts `raw_points` best-first and, if `filter_efficient`, drops
        dominated points - keeping `scratch_paths` aligned with the
        surviving points throughout.
        """
        pareto_points, sorted_eval_array, sort_indices = self._sort_pareto_points(
            raw_points
        )
        sorted_paths = [scratch_paths[i] for i in sort_indices]
        if not filter_efficient:
            logger.debug(
                f"filter_efficient=False: keeping all {len(pareto_points)} "
                "sorted points."
            )
            return pareto_points, sorted_paths, sort_indices
        pareto_points, keep_mask = self._filter_pareto_efficient(
            pareto_points, sorted_eval_array, equality_rel_tol=equality_rel_tol
        )
        kept_paths = [p for p, keep in zip(sorted_paths, keep_mask) if keep]
        return pareto_points, kept_paths, sort_indices
