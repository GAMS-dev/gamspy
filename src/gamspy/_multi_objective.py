import logging
import os
import sys
import threading
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator

import gamspy as gp
import gamspy._validation as validation
from gamspy import Sense
from gamspy._algebra.expression import Expression
from gamspy._algebra.operation import Operation
from gamspy._container import Container, _TempT
from gamspy._model import Model, Problem
from gamspy._symbols import Equation, Parameter, Variable
from gamspy._symbols.implicits import ImplicitVariable
from gamspy.exceptions import ValidationError
from gamspy.math import MathOp
from gamspy.moo_algorithms import (
    AUGMECON2,
    Lexicographic,
    MultiObjectiveResult,
    Payoff,
    RandomWeighting,
    Sandwiching,
)
from gamspy.moo_algorithms.base import BaseAlgorithm

logger = logging.getLogger("MULTI-OBJECTIVE")
logger.setLevel(logging.INFO)


class _MaxLevelFilter(logging.Filter):
    """Caps a handler at `max_level` - `Handler.setLevel` alone is only a
    floor, this adds the missing ceiling."""

    def __init__(self, max_level: int) -> None:
        super().__init__()
        self.max_level = max_level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno <= self.max_level


formatter = logging.Formatter("[%(name)s - %(levelname)s] %(message)s")

# Warnings are genuine problems, not narration - always shown on stderr,
# unconditionally, matching every other GAMSPy logger.
stderr_handler = logging.StreamHandler(sys.stderr)
stderr_handler.setLevel(logging.WARNING)
stderr_handler.setFormatter(formatter)
logger.addHandler(stderr_handler)


class _StrictOptions(BaseModel):
    """Shared pydantic config (no data fields) for MOO options."""

    model_config = ConfigDict(extra="forbid")


class MultiObjectiveOptions(_StrictOptions):
    """
    Options for the solve method of a MultiObjectiveModel that apply to all
    methods.

    Passed to :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>` as `moo_options`. For options
    specific to a single method (e.g. `iterations` for Random Weighting),
    see `method_options` and the method's dedicated options class
    (e.g. :meth:`RandomWeightingOptions <gamspy.RandomWeightingOptions>`).

    Attributes
    ----------
    debug : int, optional
        Set to 1 to activate debugging. This will create additional
        information being written to the log (see `output` of
        :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>`)
        as well as creating files to support debugging, e.g. if `savepoint` is
        activated a file `savepoint_iteration_map.csv` is written to the
        `savepoint_dir` that contains the mapping of savepoint files to the
        corresponding iteration. Set to 2 to additionally solve with
        :meth:`FreezeOptions(debug=True) <gamspy.FreezeOptions>`. Default is 0.
    savepoint : bool, optional
        If set to True, a GDX file with the solution of each Pareto point is
        saved. It contains all symbols of the container at that point.
        Existing files with the same names are overwritten. Default is False.
    savepoint_dir : str | Path, optional
        Set the directory where save point files should be saved. Per default
        the current working directory is used.
    savepoint_filename : str, optional
        Set the (base) name of the save point files. The file name gets
        extended by the row number of the Pareto point in `pareto_points` to
        generate unique file names as follows: `<savepoint_filename>_<row>.gdx`.
        Per default this option is set to the name of the method. If an empty
        string is provided the file name matches exactly with the row number:
        `<row>.gdx`.
    filter_efficient : bool, optional
        Remove dominated and duplicate points from the result of AUGMECON2
        and RandomWeighting. Default is True.
    equality_rel_tol : float, optional
        Relative tolerance to determine the equality of Pareto points. Two
        objective values obj1 and obj2 are considered equal if
        `abs(obj1-obj2) <= max(equality_rel_tol * max(abs(obj_min), abs(obj_max)), 1e-6)`.
        This formula is used to filter Pareto efficient points (see
        `filter_efficient`), to determine if a new efficient point was found
        during the Sandwiching method, and to detect objectives that are
        constant in the payoff table (min == max). Default is 0.0.
    bounds_rel_tol : float, optional
        Relative tolerance for setting the objective bounds/constraints for
        methods AUGMECON2, Lexicographic and Payoff. Methods Lexicographic
        and Payoff require to fix objectives iteratively whereas AUGMECON2
        requires to move all but one objective to the constraints and to
        vary the right-hand side (RHS) of these constraints. Setting this
        option >0.0 will relax these objective bounds/constraints which can
        be helpful for numerically challenging models. For method AUGMECON2
        the relaxation of constraints is implemented relative to the distance
        between two grid points. Default is 0.0.
    fallback_solver : str | list[str] | dict[str, dict | str | Path | None], optional
        Allows to specify fallback solver(s) for methods AUGMECON2,
        Lexicographic, Payoff, RandomWeighting and Sandwiching. For example:
        `fallback_solver="xpress,gurobi"` or
        `fallback_solver=["xpress", "gurobi"]`. If at any iteration, a solve
        terminates with an unexpected solver status or model status, the
        solve is repeated using the fallback solver(s). If a fallback solver
        is able to solve the model successfully, the method
        continues normally. This can be helpful for models that suffer from
        numerical difficulties. Fallback solvers run with their default
        options. To give them options, map each fallback solver to its
        options (used in all phases), e.g.
        `fallback_solver={"xpress": {"feastol": 1e-8}, "gurobi": None}`.
        Default is None, which means no fallback solver is used.
    initial_solver_options : dict | str | Path, optional
        Solver options for the solves of the initial phase: the lexicographic
        optimizations every method starts with, e.g. to compute the payoff
        table. The rest of a method is its main phase. Default is None, which
        means the `solver_options` of :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>` are used.

    Examples
    --------
    >>> import gamspy as gp
    >>> options = gp.MultiObjectiveOptions(equality_rel_tol=1e-4, fallback_solver="cplex")

    """

    debug: int = Field(default=0, ge=0, le=2)
    savepoint: bool = False
    savepoint_dir: str | Path | None = None
    savepoint_filename: str | None = None
    filter_efficient: bool = True
    equality_rel_tol: float = Field(default=0.0, ge=0, le=1)
    bounds_rel_tol: float = Field(default=0.0, ge=0, le=1)
    fallback_solver: str | list[str] | dict[str, dict | str | Path | None] | None = None
    initial_solver_options: dict | str | Path | None = None


class Augmecon2Options(_StrictOptions):
    """
    Options for the AUGMECON2 (epsilon-constraint) method of a
    MultiObjectiveModel.

    Passed to :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>` as `method_options` with
    `method="augmecon2"`.

    Attributes
    ----------
    gridpoints : int, optional
        Specify the number of grid points per objective function used as a
        constraint. As an example, consider a model with three objective
        functions, the Augmented Epsilon Constraint method will optimize one
        objective function using the other two as constraints. With 10 grid
        points (default) the maximum number of runs will therefore be 10x10.
        In general, increasing the number of grid points increases the
        density of the approximation. Default is 10.

    Examples
    --------
    >>> import gamspy as gp
    >>> options = gp.Augmecon2Options(gridpoints=20)

    """

    gridpoints: int = Field(default=10, ge=2)


class RandomWeightingOptions(_StrictOptions):
    """
    Options for the Random Weighting method of a MultiObjectiveModel.

    Passed to :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>` as `method_options` with
    `method="randomweighting"`.

    Attributes
    ----------
    iterations : float, optional
        Terminating condition in terms of iterations of the main phase: a
        whole number greater than 0, or inf. Default is inf, so by default the
        method runs until `time_limit` is reached.
    time_limit : float, optional
        Terminating condition in terms of time in seconds for the main phase.
        Default is 3600.
    seed : int, optional
        Set the seed for the pseudo random number generator that generates
        the weights. Set to None to set the seed to a random number. Default
        is 3141.

    Examples
    --------
    >>> import gamspy as gp
    >>> options = gp.RandomWeightingOptions(iterations=100, seed=42)

    """

    iterations: float = Field(default=float("inf"), gt=0)
    time_limit: float = Field(default=3600, gt=0)
    seed: int | None = 3141

    @field_validator("iterations")
    @classmethod
    def _whole_number_or_inf(cls, value: float) -> float:
        if value != float("inf") and not float(value).is_integer():
            raise ValueError("must be a whole number or inf")
        return value


class SandwichingOptions(_StrictOptions):
    """
    Options for the Sandwiching method of a MultiObjectiveModel.

    Passed to :meth:`MultiObjectiveModel.solve() <gamspy.MultiObjectiveModel.solve>` as `method_options` with
    `method="sandwiching"`.

    Attributes
    ----------
    gap : float, optional
        Terminating condition in terms of a gap. The gap is calculated by the
        current maximum distance between the inner and outer approximation
        divided by the initial maximum distance. Default is 0.01.
    time_limit : float, optional
        Terminating condition in terms of time in seconds for the main phase.
        Default is 3600.

    Examples
    --------
    >>> import gamspy as gp
    >>> options = gp.SandwichingOptions(gap=0.001)

    """

    gap: float = Field(default=0.01, ge=0, le=1)
    time_limit: float = Field(default=3600, gt=0)


MethodOptions = Augmecon2Options | RandomWeightingOptions | SandwichingOptions

# Options class per method; None for methods without options of their own.
_METHODS: dict[str, tuple[type[MethodOptions] | None, type[BaseAlgorithm]]] = {
    "augmecon2": (Augmecon2Options, AUGMECON2),
    "epsconstraint": (Augmecon2Options, AUGMECON2),
    "lexicographic": (None, Lexicographic),
    "payoff": (None, Payoff),
    "randomweighting": (RandomWeightingOptions, RandomWeighting),
    "sandwiching": (SandwichingOptions, Sandwiching),
}


@dataclass(frozen=True, eq=False)
class Objective:
    """
    Encapsulates a single objective for Multi-Objective Optimization.

    Attributes
    ----------
    expression : Variable | ImplicitVariable | Expression | Operation | MathOp
        A scalar objective: a variable of any type, an element of an indexed
        variable (e.g. `z["cost"]`), an expression, an operation
        (e.g. `gp.Sum(i, c[i] * x[i])`), or a math function
        (e.g. `gp.math.sqrt`).
    sense : Sense | str
        The optimization direction: "MIN" or "MAX" (case-insensitive), or
        the corresponding :meth:`Sense <gamspy.Sense>` member.
    name : str, optional
        The name of the objective, used as its column label in the results.
        If it is omitted, the name of `expression` is used (e.g. `z("cost")`
        for an element of an indexed variable) - only possible when
        `expression` is a variable or an element of one; `name` is required
        whenever it isn't (an expression, operation, or math function). Names
        must be unique within a
        :meth:`MultiObjectiveModel <gamspy.MultiObjectiveModel>`.
    """

    expression: Variable | ImplicitVariable | Expression | Operation | MathOp
    sense: Sense | str
    name: str | None = None

    def __post_init__(self) -> None:
        allowed = [Sense.MIN.value, Sense.MAX.value]
        sense = self.sense.upper() if isinstance(self.sense, str) else self.sense
        if sense not in allowed:
            raise ValueError(f"Allowed sense values: {allowed} but found {self.sense}.")
        object.__setattr__(self, "sense", Sense(sense))

        if not isinstance(
            self.expression,
            (Variable, ImplicitVariable, Expression, Operation, MathOp),
        ):
            raise TypeError(
                "Objective's `expression` must be a Variable, ImplicitVariable, "
                f"Expression, Operation, or MathOp but {type(self.expression)} given"
            )
        if self.expression.domain:
            raise ValidationError(
                "Objective's `expression` must be scalar, but it has "
                f"dimension {len(self.expression.domain)}."
            )
        if self.name is None:
            if isinstance(self.expression, Variable):
                name = self.expression.name
            elif isinstance(self.expression, ImplicitVariable):
                name = self.expression.gamsRepr()
            else:
                raise ValidationError(
                    "`name` is required when `expression` is not a Variable or "
                    "an element of one."
                )
            object.__setattr__(self, "name", name)


@dataclass(frozen=True)
class _ResolvedObjective:
    """An `Objective` as the algorithms see it, backed by a `Variable`."""

    name: str
    sense: Sense
    variable: Variable


class MultiObjectiveModel:
    """
    Multi-Objective GAMSPy Model.

    Parameters
    ----------
    container : Container
        The Container object that this model belongs to.
    objectives : Sequence[Objective]
        One :meth:`Objective <gamspy.Objective>` per objective function.
    equations : Sequence[Equation], optional
        A list or sequence of Equation objects that define the constraints of the model.
        No equations are used by default.
    problem : Problem | str, optional
        The type of mathematical problem to solve (e.g., 'LP', 'MIP', 'NLP').
        Default is Problem.MIP.
    name : str, optional
        Name of the model. If omitted, a unique name is generated automatically.
    description : str, optional
        A human-readable description of the model.

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> x = gp.Variable(m, "x", type="Positive")
    >>> y = gp.Variable(m, "y", type="Positive")
    >>> cap = gp.Equation(m, "cap", definition=x + y <= 10)
    >>> moo = gp.MultiObjectiveModel(
    ...     m,
    ...     objectives=[gp.Objective(x, "max", name="x"), gp.Objective(y, "max", name="y")],
    ...     equations=[cap],
    ...     problem="LP",
    ... )
    >>> pareto_front = moo.solve(
    ...     method="augmecon2", method_options=gp.Augmecon2Options(gridpoints=3)
    ... )
    >>> pareto_front.pareto_points.values.tolist()
    [[10.0, 0.0], [5.0, 5.0], [0.0, 10.0]]

    """

    def __init__(
        self,
        container: Container | None = None,
        objectives: Sequence[Objective] | None = None,
        equations: Sequence[Equation] | None = None,
        problem: Problem | str = Problem.MIP,
        name: str | None = None,
        description: str = "",
    ) -> None:
        if container is not None and not isinstance(container, Container):
            raise TypeError(
                f"Container must be of type `Container` but found {type(container)}"
            )
        if container is None:
            try:
                container = gp._ctx_managers[(os.getpid(), threading.get_native_id())]
            except KeyError as e:
                raise ValidationError(
                    "MultiObjectiveModel is missing required argument `container`."
                ) from e

        if not objectives:
            raise ValidationError("`objectives` must not be empty.")
        for obj in objectives:
            if not isinstance(obj, Objective):
                raise TypeError(
                    "`objectives` must contain only Objective instances but "
                    f"found {type(obj)}"
                )

        # Objective.__post_init__ always fills in `name`.
        names = [cast("str", obj.name) for obj in objectives]
        duplicates = sorted(n for n, count in Counter(names).items() if count > 1)
        if duplicates:
            raise ValidationError(
                f"Objective names must be unique, but {duplicates} occur more "
                "than once. Pass a distinct `name` to each Objective."
            )

        self.container = container
        self.objectives = objectives
        if name is not None:
            name = validation.validate_name(name)
            self.name = validation.validate_model_name(name)
        else:
            self.name = self.container._get_symbol_name(prefix="moo")
        self.description = description
        self.equations = list(equations) if equations is not None else []
        self.problem, _ = validation.validate_model(
            self.equations, None, problem, Sense.FEASIBILITY
        )

        # Set by `solve()` for the duration of a solve: the objectives backed
        # by internal variables, and `equations` plus their defining equations.
        self._objectives: list[_ResolvedObjective] = []
        self._equations: list[Equation] = []
        self._temp_stack = ExitStack()

    def _temp_symbol(self, cls: type[_TempT], **kwargs: str) -> _TempT:
        return self._temp_stack.enter_context(
            self.container._temp_symbol(cls, **kwargs)
        )

    def _temp_parameter(self, value: float, description: str = "") -> Parameter:
        parameter = self._temp_symbol(Parameter, description=description)
        parameter.setRecords(value)
        return parameter

    def _temp_model(
        self,
        *,
        problem: Problem | str,
        equations: Sequence[Equation],
        sense: Sense,
        objective: Variable | Expression,
        description: str = "",
    ) -> Model:
        return self._temp_stack.enter_context(
            self.container._temp_model(
                problem=problem,
                equations=equations,
                sense=sense,
                objective=objective,
                description=description,
            )
        )

    def _materialize_objectives(self) -> None:
        """Backs every objective by a free variable and the equation that sets
        it to the objective's expression. The methods change the bounds of
        this variable, never those of the user's own variables."""
        self._objectives = []
        self._equations = list(self.equations)
        for obj in self.objectives:
            variable = self._temp_symbol(Variable)
            equation = self._temp_symbol(Equation)
            equation[...] = obj.expression == variable
            self._objectives.append(
                _ResolvedObjective(cast("str", obj.name), Sense(obj.sense), variable)
            )
            self._equations.append(equation)

    def solve(
        self,
        method: str,
        method_options: MethodOptions | None = None,
        moo_options: MultiObjectiveOptions | None = None,
        solver: str | None = None,
        solver_options: dict | str | Path | None = None,
        output: TextIO | None = None,
    ) -> MultiObjectiveResult:
        """
        Main method for solving the MOO problem.

        Parameters
        ----------
        method : str
            The name of the method to use: "augmecon2" (alias "epsconstraint"),
            "lexicographic", "payoff", "randomweighting" or "sandwiching"
            (case-insensitive). If fewer than two objectives are non-constant
            in the payoff table (min < max), "augmecon2", "randomweighting"
            and "sandwiching" are skipped and return the payoff table's points
            unfiltered.
        method_options : Augmecon2Options | RandomWeightingOptions | SandwichingOptions, optional
            The options for the chosen method:
            :meth:`Augmecon2Options <gamspy.Augmecon2Options>`,
            :meth:`RandomWeightingOptions <gamspy.RandomWeightingOptions>` or
            :meth:`SandwichingOptions <gamspy.SandwichingOptions>`. Passing the
            options class of a different method raises a `TypeError`. If
            omitted, the method's defaults are used. "lexicographic" and
            "payoff" have no options of their own.
        moo_options : MultiObjectiveOptions, optional
            :meth:`MultiObjectiveOptions <gamspy.MultiObjectiveOptions>` that
            apply to all methods.
        solver : str, optional
            The solver for all solves. Default: the default solver for the
            problem type.
        solver_options : dict | str | Path, optional
            The solver options for all solves. If `initial_solver_options` of
            :meth:`MultiObjectiveOptions <gamspy.MultiObjectiveOptions>` is set,
            the initial phase uses it instead.
        output : TextIO, optional
            Where to write the solver and MOO logs, for example `sys.stdout`.
            Set `debug` of
            :meth:`MultiObjectiveOptions <gamspy.MultiObjectiveOptions>` for
            detailed MOO logs.

        Returns
        -------
        MultiObjectiveResult
            The Pareto points, plus method-specific extras. See
            :meth:`MultiObjectiveResult <gamspy.MultiObjectiveResult>`.
        """
        entry = _METHODS.get(method.lower())
        if entry is None:
            raise NotImplementedError(f"Method {method} is not implemented.")
        expected_cls, method_cls = entry

        if expected_cls is None:
            if method_options is not None:
                raise TypeError(f"method={method!r} takes no method_options")
        elif method_options is None:
            method_options = expected_cls()
        elif type(method_options) is not expected_cls:
            raise TypeError(
                f"method={method!r} requires {expected_cls.__name__}, "
                f"got {type(method_options).__name__}"
            )

        if moo_options is None:
            moo_options = MultiObjectiveOptions()
        elif not isinstance(moo_options, MultiObjectiveOptions):
            raise TypeError(
                "`moo_options` must be a MultiObjectiveOptions but found "
                f"{type(moo_options)}"
            )

        # Toggle debug logging based on user preference.
        if moo_options.debug >= 1:
            logger.setLevel(logging.DEBUG)
        else:
            # Ensure it resets to INFO in case the same container/model is solved twice
            logger.setLevel(logging.INFO)

        method_instance = method_cls(self)

        # No handler is attached for DEBUG/INFO unless the caller passed `output`
        output_handler = None
        if output is not None:
            output_handler = logging.StreamHandler(output)
            output_handler.setLevel(logging.DEBUG)
            if output is sys.stdout:
                # stderr_handler already puts warnings on the same terminal -
                # don't print them a second time here. A distinct stream (a
                # real file, StringIO, ...) has no such overlap, so it gets
                # the complete transcript, warnings included.
                output_handler.addFilter(_MaxLevelFilter(logging.INFO))
            output_handler.setFormatter(formatter)
            logger.addHandler(output_handler)

        try:
            with ExitStack() as temp_stack:
                self._temp_stack = temp_stack
                self._materialize_objectives()
                logger.debug(f"Starting MOO solve using method: {method!r}")
                logger.debug(f"method_options: {method_options}")
                logger.debug(f"moo_options: {moo_options}")

                return method_instance.run(
                    method_options=method_options,
                    moo_options=moo_options,
                    solver=solver,
                    solver_options=solver_options,
                    output=output,
                )
        finally:
            self._objectives = []
            self._equations = []
            if output_handler is not None:
                logger.removeHandler(output_handler)
