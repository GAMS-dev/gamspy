from __future__ import annotations

import logging
from typing import TYPE_CHECKING, TypedDict

import numpy as np

import gamspy.utils as utils
from gamspy import Model, Sense
from gamspy._symbols import Equation, Parameter, Variable
from gamspy.exceptions import ValidationError

from ._solve_helpers import (
    level_of,
    sense_sign,
    solve_with_fallback,
    weighted_sum_expr,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import TextIO

    from gamspy._multi_objective import MultiObjectiveModel, _ResolvedObjective

logger = logging.getLogger("MULTI-OBJECTIVE")


class PointData(TypedDict):
    """Data stored per point in `InnerApproximation.points`."""

    weights: tuple[float, ...]
    beta: float
    unscaled: tuple[float, ...]
    savepoint: Path | None


class HyperplaneData(TypedDict):
    """Data stored per facet in `InnerApproximation.hyperplanes`."""

    normal: tuple[float, ...]
    offset: float
    error: float


def build_weighted_sum_model(
    moo_model: MultiObjectiveModel,
    active_objectives: list[_ResolvedObjective],
    minobj: list[float],
    maxobj: list[float],
    range_: list[float],
) -> tuple[Model, list[Parameter], list[Variable], Variable]:
    """
    Builds Sandwiching's weighted-sum model. For each active objective, a
    conification slack `U[i] >= 0` and a `scaled_objV[i]` tied to the real
    objective variable via `(direction*(objV-minobj)-U)/range`, plus a
    one-sided bound (`obj_up`/`obj_lo`) that lets `U` extend and flatten the
    dominated side of objective space (reduces the number of dominated
    points found for 3+ objectives). `WS_objV` maximizes `sum(weights[i] *
    scaled_objV[i])`; `weights` is the only modifiable.

    Returns `(model, weights, scaled_objv, ws_objv)`. The caller is
    responsible for `model.freeze(modifiables=weights)`.
    """
    container = moo_model.container
    n = len(active_objectives)

    weights = [
        Parameter(container, utils._get_unique_name("weights"), records=0.0)
        for _ in range(n)
    ]
    scaled_objv = [
        Variable(container, utils._get_unique_name("scaled_objv"), type="Free")
        for _ in range(n)
    ]
    u = [
        Variable(
            container,
            utils._get_unique_name("u"),
            type="Positive",
            description="additional decision variable for conification",
        )
        for _ in range(n)
    ]
    ws_objv = Variable(container, utils._get_unique_name("ws_objv"), type="Free")

    constraints = []
    for i, obj in enumerate(active_objectives):
        direction = sense_sign(obj)

        # scaled objective including the direction -> scaled_objV is used
        # for calculations in the objective space (convex hull, hyperplanes,
        # normals, etc.)
        scale_eq = Equation(
            container,
            utils._get_unique_name("scale_eq"),
            description="scaled objective functions",
        )
        scale_eq[...] = (direction * (obj.variable - minobj[i]) - u[i]) / range_[
            i
        ] == scaled_objv[i]
        constraints.append(scale_eq)

        # conification of objective space with U: extends and flattens the
        # dominated objective space to reduce the number of dominated points
        # found for more than two objectives
        if direction == -1:
            bound_eq = Equation(
                container,
                utils._get_unique_name("bound_eq"),
                description="upper bound for objective functions (min)",
            )
            bound_eq[...] = obj.variable + u[i] <= maxobj[i]
        else:
            bound_eq = Equation(
                container,
                utils._get_unique_name("bound_eq"),
                description="lower bound for objective functions (max)",
            )
            bound_eq[...] = obj.variable - u[i] >= minobj[i]
        constraints.append(bound_eq)

    ws_eq = Equation(
        container,
        utils._get_unique_name("ws_eq"),
        description="weighted sum of scaled objectives to be maximized",
    )
    ws_eq[...] = ws_objv == weighted_sum_expr(weights, scaled_objv)
    constraints.append(ws_eq)

    model = Model(
        container=container,
        name=utils._get_unique_name("sandwiching"),
        description=moo_model.description,
        problem=moo_model.problem,
        equations=moo_model._equations + constraints,
        sense=Sense.MAX,
        objective=ws_objv,
    )
    return model, weights, scaled_objv, ws_objv


def build_ops_model(
    moo_model: MultiObjectiveModel,
    active_objectives: list[_ResolvedObjective],
) -> tuple[Model, list[Parameter], list[list[Parameter]], list[Parameter], Variable]:
    """
    OPS model to calculate the distance between the IPS and the OPS. OPS
    model implemented as in Koenen et al. (2023): The distance for each
    hyperplane of the IPS is calculated using a relevant subset of the OPS
    inequalities (SUB) instead of all OPS inequalities as in Solanki et al.
    (1993). This way we have a constant number of inequalities. The
    calculations are done in the scaled objective space. The constraints
    always include the initial bounding box of the OPS.

    The vertices of a hyperplane of the IPS are as many as we have
    objectives.
    """
    container = moo_model.container
    n_active = len(active_objectives)
    ops_normal = [
        Parameter(
            container,
            utils._get_unique_name("ops_normal"),
            records=0.0,
            description="outward normal of the hyperplane connecting vertices of the IPS",
        )
        for _ in range(n_active)
    ]
    y = [
        Variable(
            container,
            utils._get_unique_name("y"),
            type="Free",
            description="objectives that by maximizing provide a point on the "
            "OPS with the maximum distance to the considered hyperplane of "
            "the IPS",
        )
        for _ in range(n_active)
    ]
    ws_y = Variable(
        container,
        utils._get_unique_name("ws_y"),
        type="Free",
        description="weighted sum of objectives to be maximized",
    )
    ops_weights = [
        [
            Parameter(
                container,
                utils._get_unique_name("ops_weights"),
                records=0.0,
                description="weights per vertex",
            )
            for _ in range(n_active)
        ]
        for _ in range(n_active)
    ]
    ops_beta = [
        Parameter(
            container,
            utils._get_unique_name("ops_beta"),
            records=0.0,
            description="weighted sum of vertex",
        )
        for _ in range(n_active)
    ]

    # Upper and lower bounds for scaled objectives are the initial
    # hyperplanes of the OPS (initial bounding box of the OPS)
    constraints = []
    for i, obj in enumerate(active_objectives):
        up_eq = Equation(
            container,
            utils._get_unique_name("up_eq"),
            description="upper bound for scaled objectives",
        )
        lo_eq = Equation(
            container,
            utils._get_unique_name("lo_eq"),
            description="lower bound for scaled objectives",
        )
        if sense_sign(obj) == -1:
            up_eq[...] = y[i] <= 0
            lo_eq[...] = y[i] >= -1
        else:
            up_eq[...] = y[i] <= 1
            lo_eq[...] = y[i] >= 0
        constraints.append(up_eq)
        constraints.append(lo_eq)

    # Relevant subset of halfspaces of the OPS
    for v in range(n_active):
        vertex_eq = Equation(
            container,
            utils._get_unique_name("vertex_eq"),
            description="relevant subset of halfspaces of the OPS",
        )
        vertex_eq[...] = weighted_sum_expr(ops_weights[v], y) <= ops_beta[v]
        constraints.append(vertex_eq)

    ws_eq = Equation(container, utils._get_unique_name("ws_eq"))
    ws_eq[...] = ws_y == weighted_sum_expr(ops_normal, y)
    constraints.append(ws_eq)

    model = Model(
        container=container,
        name=utils._get_unique_name("sandwiching_ops"),
        problem="LP",
        equations=constraints,
        sense=Sense.MAX,
        objective=ws_y,
    )
    return model, ops_normal, ops_weights, ops_beta, ws_y


class InnerApproximation:
    """
    A class to represent the inner approximation.

    Attributes:
        hyperplanes (dict):     Dictionary that contains information about hyperplanes of the inner approximation. The vertices
                                of a hyperplane are used as the key. The value is another dictionary that contains the "normal"
                                and "offset" of the hyperplane, as well as the distance of the hyperplane to the OPS ("error").

        points (dict):          Dictionary that collects information about points of the inner approximation. The scaled point
                                coordinates are used as the key. The value is another dictionary the contains the "weights"
                                that were used to find the point, the weighted sum ("beta"), the "unscaled" point coordinates and
                                the corresponding savepoint file ("savepoint", None if not applicable).

        used_weights (set):     Set of weights (as tuples) that have been used before
    """

    def __init__(
        self,
        ops_normal: list[Parameter],
        ops_weights: list[list[Parameter]],
        ops_beta: list[Parameter],
        initial_points: dict[tuple[float, ...], PointData],
        *,
        ops_model: Model,
        ws_y_var: Variable,
        solver: str | None,
        solver_options: dict | str | Path | None,
        output: TextIO | None,
        debug: int,
        equality_abs_tol_scaled: list[float],
    ) -> None:
        """
        Constructs all attributes for the InnerApproximation object.

        Parameters:
            ops_normal, ops_weights, ops_beta (Parameter): modifiable
                parameters of the frozen OPS model
            initial_points (dict): Dictionary that initializes the points dictionary
        """
        try:
            from scipy.spatial import ConvexHull, QhullError
        except ModuleNotFoundError as e:
            raise ValidationError(
                'scipy is required for method="sandwiching". Install it '
                "with `pip install scipy`."
            ) from e
        self._convex_hull = ConvexHull

        # OPS model modifier
        self._ops_model = ops_model
        self._ops_normal = ops_normal
        self._ops_weights = ops_weights
        self._ops_beta = ops_beta
        self._ws_y_var = ws_y_var
        self._solver = solver
        self._solver_options = solver_options
        self._output = output
        self._debug = debug

        # initialize points dictionary
        self.points: dict[tuple[float, ...], PointData] = initial_points

        # used weights
        self.used_weights: set[tuple[float, ...]] = set()

        # initialize IPS hyperplanes dictionary
        # The set of hyperplanes could be all hyperplanes of the IPS or a relevant subset (with error > 0)
        # If we keep only the relevant subset we end up recalculating the error for hyperplanes therefore we keep all
        self.hyperplanes: dict[tuple[tuple[float, ...], ...], HyperplaneData] = {}

        self.equality_abs_tol_scaled = equality_abs_tol_scaled

        try:
            self.update()
        except QhullError as e:
            raise ValidationError(
                "Sandwiching: the payoff table's points don't span all active "
                "objectives (e.g. duplicate or coplanar points from redundant "
                "objectives), so no initial inner approximation can be built."
            ) from e

    def update(self) -> None:
        """Updates self.hyperplanes - the hyperplanes of the IPS."""
        # the convex hull requires at least number of objectives + 1 extreme
        # points to not fail
        points_keys = list(self.points.keys())
        hull = self._convex_hull(np.array(points_keys))
        # hull.equations provides the outward-facing unit normals (l2-norm)
        # and an offset to define the hyperplanes, one row per simplex:
        # http://www.qhull.org/html/index.htm#description
        updated_hyperplanes: dict[tuple[tuple[float, ...], ...], HyperplaneData] = {}
        for simplex, (*normal, offset) in zip(
            hull.simplices.tolist(), hull.equations.tolist()
        ):
            vertices = tuple(sorted(points_keys[s] for s in simplex))
            cached = self.hyperplanes.get(vertices)
            if cached is not None:
                # facet unchanged since the last update; reuse it, but force
                # its error to 0 if its weights have been used meanwhile.
                if cached["normal"] in self.used_weights:
                    cached["error"] = 0.0
                updated_hyperplanes[vertices] = cached
                continue

            rounded_normal = tuple(round(w, 6) for w in normal)
            # distance of hyperplane to the OPS is 0 if its weights have
            # already been used or if all its weights are negative
            if rounded_normal in self.used_weights or all(
                w < 0 for w in rounded_normal
            ):
                error = 0.0
            else:
                error = self.distance_to_OPS(vertices, rounded_normal, offset)
            updated_hyperplanes[vertices] = {
                "normal": rounded_normal,
                "offset": offset,
                "error": error,
            }
        self.hyperplanes.clear()
        self.hyperplanes.update(updated_hyperplanes)

    def distance_to_OPS(
        self,
        vertices: tuple[tuple[float, ...], ...],
        h_normal: tuple[float, ...],
        h_offset: float,
    ) -> float:
        """
        Calculates the distance of a IPS hyperplane to the OPS. Implemented
        based on Koenen et al. (2023): The distance for each hyperplane of
        the IPS is calculated using a relevant subset of the OPS
        inequalities (SUB) instead of all OPS inequalities as in Solanki et
        al. (1993).

        Parameters:
            vertices (tuple):   Sorted vertices of the IPS hyperplane
            h_normal (tuple):   Outward normal of the hyperplane connecting vertices of the IPS
            h_offset (float):   Offset of the hyperplane connecting vertices of the IPS

        Returns:
            distance (float):   Distance of the IPS hyperplane to the OPS
        """
        n = len(h_normal)
        for j in range(n):
            self._ops_normal[j].setRecords(h_normal[j])
        for i, v in enumerate(vertices):
            vertex = self.points[v]
            for j in range(n):
                self._ops_weights[i][j].setRecords(vertex["weights"][j])
            self._ops_beta[i].setRecords(vertex["beta"])

        # No fallback solver: the OPS (outer approximation) model is a small LP,
        # independent of the user's model,
        # to calculate the distance between inner and outer approximation.
        solve_with_fallback(
            self._ops_model,
            self._solver,
            self._solver_options,
            fallback_solver=None,
            on_failure="raise",
            context="sandwiching OPS distance",
            debug=self._debug,
            output=self._output,
        )
        WS_Y = level_of(self._ws_y_var)
        # distance of the point (WS_Y) on the OPS to the hyperplane of the IPS (h_offset)
        # abs(WS_Y + h_offset) since the weights are returned normalized (l2-norm) by ConvexHull
        distance = abs(WS_Y + h_offset)
        return distance

    def select_next_hyperplane(
        self,
    ) -> tuple[tuple[tuple[float, ...], ...], float]:
        """
        Select the next hyperplane with the largest distance to the OPS.
        This hyperplane has the largest potential to decrease the gap
        between the IPS and OPS.

        Returns:
            vertices (tuple):                   Vertices of the selected hyperplane
            hyperplane_info['error'] (float):   Distance of the selected hyperplane to the OPS ("error")
        """
        vertices, hyperplane_info = max(
            self.hyperplanes.items(), key=lambda k: k[1]["error"]
        )
        return vertices, hyperplane_info["error"]

    def is_new_point(self, new_point: tuple[float, ...]) -> bool:
        """Checks whether `new_point` is distinct from every point already
        in `self.points`, within `equality_abs_tol_scaled` (component-wise).
        Used to decide whether a weighted-sum solve actually found a new
        Pareto point or just rediscovered one already known."""
        tol = self.equality_abs_tol_scaled
        for IPS_point in self.points:
            if all(abs(c - e) <= t for c, e, t in zip(new_point, IPS_point, tol)):
                return False
        return True

    def add_point(
        self,
        p: tuple[float, ...],
        weights: tuple[float, ...],
        beta: float,
        unscaled: tuple[float, ...],
        savepoint: Path | None,
    ) -> None:
        """
        Adds a point to self.points.

        Parameters:
            p (tuple):          Scaled point coordinates
            weights (tuple):    Weights that were used to find the point
            beta (float):       Weighted sum of the point and weights
            unscaled (tuple):   Unscaled point coordinates
            savepoint (string): Savepoint file (None if option savepoint disabled)
        """
        self.points[p] = {
            "weights": weights,
            "beta": beta,
            "unscaled": unscaled,
            "savepoint": savepoint,
        }

    def return_pareto_points(
        self, n_active: int
    ) -> tuple[list[tuple[float, ...]], list, list[tuple[int, ...]] | None]:
        """
        Get IPS points and corresponding savepoint files from hyperplanes
        with positive normals.

        Returns `(IPS_points, IPS_savepoints, facets)`: the Pareto points and
        their savepoints, plus `facets` - for each efficient hyperplane, a
        tuple of its vertices' indices into `IPS_points` - or `None` if no
        efficient hyperplane was found (see the fallback below).
        """
        efficient_hyperplanes = [
            k for k, v in self.hyperplanes.items() if all(w > 0 for w in v["normal"])
        ]
        IPS_points_dict = {
            self.points[p]["unscaled"]: self.points[p]["savepoint"]
            for k in efficient_hyperplanes
            for p in k
        }
        IPS_points = list(IPS_points_dict.keys())

        if not IPS_points:
            logger.warning("No efficient IPS hyperplanes. Returning the anchor points.")
            anchor_points = list(self.points)[:n_active]
            IPS_points = [self.points[p]["unscaled"] for p in anchor_points]
            IPS_savepoints = [self.points[p]["savepoint"] for p in anchor_points]
            return IPS_points, IPS_savepoints, None

        IPS_savepoints = list(IPS_points_dict.values())
        index_of = {p: i for i, p in enumerate(IPS_points)}
        facets = [
            tuple(index_of[self.points[p]["unscaled"]] for p in k)
            for k in efficient_hyperplanes
        ]
        return IPS_points, IPS_savepoints, facets
