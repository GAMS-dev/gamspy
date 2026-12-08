from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError as PydanticValidationError
from test_multi_objective_reference import (
    _MOO02_CAPACITY,
    _MOO02_CO2,
    _approx_df,
    _approx_series,
    _build_moo03_model,
    _build_power_model,
    _zero_obj_co2,
)

import gamspy.math as math
from gamspy import (
    Augmecon2Options,
    Container,
    Equation,
    Model,
    MultiObjectiveModel,
    MultiObjectiveOptions,
    Objective,
    Options,
    Parameter,
    Problem,
    RandomWeightingOptions,
    SandwichingOptions,
    Sense,
    Set,
    Sum,
    Variable,
)
from gamspy.exceptions import GamspyException, ValidationError

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    """Solve with threads=1, like the moo.gms tests: many small solves, where
    extra threads only add overhead. Restored afterwards so other test modules
    keep the default."""
    field = Options.model_fields["threads"]
    default = field.default
    field.default = 1
    Options.model_rebuild(force=True)
    yield
    field.default = default
    Options.model_rebuild(force=True)


def _two_var_model(m: Container) -> tuple[Variable, Variable, Equation]:
    x = Variable(m, "x", type="Positive")
    y = Variable(m, "y", type="Positive")
    cap = Equation(m, "cap", definition=x + y <= 10)
    return x, y, cap


def _two_var_moo(m: Container) -> MultiObjectiveModel:
    x, y, cap = _two_var_model(m)
    return MultiObjectiveModel(
        container=m,
        objectives=[Objective(x, Sense.MAX), Objective(y, Sense.MAX, name="y")],
        equations=[cap],
        problem=Problem.LP,
    )


# ============================================================================
# AUGMECON2
# ============================================================================


def test_non_free_objective_variable():
    """Any objective variable type works, not just Free, since every
    objective gets an internal free variable."""
    m = Container()
    x = Variable(m, "x", type="Positive")
    y = Variable(m, "y", type="Positive")
    Equation(m, "eq", definition=x + y <= 10)

    obj_x = Variable(m, "obj_x", type="Positive")
    obj_y = Variable(m, "obj_y", type="Positive")
    Equation(m, "def_obj_x", definition=obj_x == x)
    Equation(m, "def_obj_y", definition=obj_y == y)

    moo = MultiObjectiveModel(
        container=m,
        equations=m.getEquations(),
        objectives=[
            Objective(obj_x, Sense.MAX, name="x"),
            Objective(obj_y, Sense.MAX, name="y"),
        ],
        problem=Problem.LP,
    )
    result = moo.solve(
        method="epsconstraint", method_options=Augmecon2Options(gridpoints=3)
    )
    _approx_df(result, ["x", "y"], [(10, 0), (5, 5), (0, 10)])


def test_indexed_variable_element_objective():
    """An element of an indexed variable works as an objective and is
    labeled by its GAMS representation."""
    m = Container()
    k = Set(m, "k", records=["x", "y"])
    z = Variable(m, "z", type="Positive", domain=k)
    cap = Equation(m, "cap", definition=Sum(k, z[k]) <= 10)

    moo = MultiObjectiveModel(
        container=m,
        equations=[cap],
        objectives=[Objective(z["x"], Sense.MAX), Objective(z["y"], Sense.MAX)],
        problem=Problem.LP,
    )
    result = moo.solve(
        method="epsconstraint", method_options=Augmecon2Options(gridpoints=3)
    )
    _approx_df(result, ['z("x")', 'z("y")'], [(10, 0), (5, 5), (0, 10)])


def test_objective_name_defaults_to_variable_name():
    """An unnamed objective is labeled by its variable's name."""
    m = Container()
    x, y, cap = _two_var_model(m)
    obj_x = Objective(x, Sense.MAX)
    assert obj_x.name == "x"
    moo = MultiObjectiveModel(
        container=m,
        objectives=[obj_x, Objective(y, Sense.MAX, name="custom")],
        equations=[cap],
        problem=Problem.LP,
    )
    result = moo.solve(
        method="augmecon2", method_options=Augmecon2Options(gridpoints=3)
    )
    _approx_df(result, ["x", "custom"], [(10, 0), (5, 5), (0, 10)])


def test_augmecon2_grid():
    """`grid` holds the right-hand sides of the objective used as a
    constraint: y's range [0, 10] split into 3 grid points."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(
        method="augmecon2", method_options=Augmecon2Options(gridpoints=3)
    )
    assert list(result.grid) == ["y"]
    assert result.grid["y"] == pytest.approx([0.0, 5.0, 10.0])


def test_grid_absent_when_skipped_or_other_method():
    """`grid` is AUGMECON2-specific and only set when AUGMECON2 ran."""
    m = Container()
    assert _two_var_moo(m).solve(method="payoff").grid is None
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=1)
    assert moo.solve(method="augmecon2").grid is None


# ============================================================================
# Lexicographic
# ============================================================================


def test_lexicographic_two_var():
    """method="lexicographic" optimizes objectives in the order given,
    fixing each one before the next - here maximizing x then y under
    x+y<=10 lands on the unique vertex (10, 0)."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(method="lexicographic")
    _approx_df(result, ["x", "y"], [(10, 0)])


def test_lexicographic_power_model():
    """Three-objective lexicographic chain: cost, then CO2emission, then
    endogenous."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(method="lexicographic")
    _approx_df(result, ["cost", "CO2emission", "endogenous"], [(2112000, 85824, 57600)])


def test_lexicographic_single_objective():
    """A single-objective model reduces the chain to one plain solve."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=1)
    result = moo.solve(method="lexicographic")
    _approx_df(result, ["cost"], [(2112000,)])


def test_lexicographic_savepoint(tmp_path):
    """`moo_options.savepoint` writes exactly one GDX for the single point
    returned, named like every other method's savepoints."""
    m = Container()
    moo = _two_var_moo(m)
    moo.solve(
        method="lexicographic",
        moo_options=MultiObjectiveOptions(savepoint=True, savepoint_dir=str(tmp_path)),
    )
    assert [p.name for p in tmp_path.iterdir()] == ["lexicographic_0.gdx"]


# ============================================================================
# Payoff
# ============================================================================


def test_payoff_two_var():
    """Payoff table on a trivial 2-objective LP: each anchor row fixes one
    objective at its optimum then optimizes the other; `min`/`max` summarize
    each column."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(method="payoff")
    _approx_df(result, ["x", "y"], [(10, 0), (0, 10)], index=["x", "y"])
    _approx_series(result.min, ["x", "y"], [0, 0])
    _approx_series(result.max, ["x", "y"], [10, 10])


def test_payoff_standalone_output():
    """Regression check for `method="payoff"` on its own (3 anchor rows,
    full-width columns; `min`/`max` as separate fields)."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(method="payoff")
    columns = ["cost", "CO2emission", "endogenous"]
    expected = [
        (2112000, 85824, 57600),
        (4470000, 20340, 20000),
        (3630000, 87840, 81000),
    ]
    _approx_df(result, columns, expected, index=columns)
    _approx_series(result.min, columns, [2112000, 20340, 20000])
    _approx_series(result.max, columns, [4470000, 87840, 81000])


def test_payoff_rejects_method_options():
    """`method="payoff"` has no options class, so passing one is an error."""
    m = Container()
    moo = _two_var_moo(m)
    with pytest.raises(TypeError, match="takes no method_options"):
        moo.solve(method="payoff", method_options=Augmecon2Options())


# ============================================================================
# Random Weighting
# ============================================================================


def test_randomweighting_two_var():
    """Random Weighting on the same trivial LP lands on the same two
    vertices as AUGMECON2/Payoff."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=10, seed=1),
    )
    _approx_df(result, ["x", "y"], [(10, 0), (0, 10)])


def test_random_weighting_single_objective():
    """RandomWeighting NBOBJ=1 case - a single remaining
    anchor point is returned directly, no weighting needed."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=1)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=5),
    )
    _approx_df(result, ["cost"], [(2112000,)])


# ============================================================================
# Sandwiching
# ============================================================================


def test_sandwiching_two_var():
    """Sandwiching on the trivial LP lands on the same two vertices as every
    other method."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(method="sandwiching")
    _approx_df(result, ["x", "y"], [(10, 0), (0, 10)])


def test_sandwiching_facets_field():
    """`result.facets` is only set by Sandwiching, and is a list of
    row-index tuples into `result.pareto_points` - one tuple per facet of
    the Pareto front, each with as many indices as active objectives."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(method="sandwiching")
    facets = result.facets
    assert facets is not None
    assert facets in ([(0, 1)], [(1, 0)])
    for facet in facets:
        assert len(facet) == 2
        assert all(0 <= i < len(result.pareto_points) for i in facet)


def test_sandwiching_facets_field_absent_for_other_methods():
    """`facets` is Sandwiching-specific - no other method sets it."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(method="augmecon2")
    assert result.facets is None


def test_sandwiching_facets_are_supporting_planes():
    """Every facet of the bensolvehedron (3-objective) example is a
    supporting plane of the returned points with a normal pointing into the
    Pareto front, and every point lies on a facet."""
    moo = _build_moo03_model(p_val=3, m_val=3)
    result = moo.solve(
        method="sandwiching", method_options=SandwichingOptions(gap=0.15)
    )
    # All objectives are MIN, so the points are already in minimization form.
    points = result.pareto_points.to_numpy()
    assert result.facets
    for facet in result.facets:
        corners = points[list(facet)]
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        normal = normal if normal.sum() > 0 else -normal
        assert np.all(normal >= -1e-9)
        offsets = points @ normal - corners[0] @ normal
        assert np.all(offsets >= -1e-6)
    assert {i for facet in result.facets for i in facet} == set(range(len(points)))


def test_sandwiching_rejects_non_lp():
    """method="sandwiching" only supports LP/RMIP."""
    m = Container()
    x, y, cap = _two_var_model(m)
    moo = MultiObjectiveModel(
        container=m,
        objectives=[Objective(x, Sense.MAX), Objective(y, Sense.MAX, name="y")],
        equations=[cap],
        problem=Problem.MIP,
    )
    with pytest.raises(ValidationError, match='"LP" or "RMIP"'):
        moo.solve(method="sandwiching")


def test_sandwiching_accepts_lowercase_problem():
    """`problem` is case-insensitive, like for Model."""
    m = Container()
    x, y, cap = _two_var_model(m)
    moo = MultiObjectiveModel(
        container=m,
        objectives=[Objective(x, Sense.MAX), Objective(y, Sense.MAX, name="y")],
        equations=[cap],
        problem="lp",
    )
    moo.solve(method="sandwiching")


def test_sandwiching_filter_efficient_has_no_effect():
    """Sandwiching's own hyperplane selection is its filtering step, so
    `filter_efficient=False` changes nothing."""
    moo_default = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=3)
    result_default = moo_default.solve(method="sandwiching")

    moo_unfiltered = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=3)
    result_unfiltered = moo_unfiltered.solve(
        method="sandwiching",
        moo_options=MultiObjectiveOptions(filter_efficient=False),
    )
    pd.testing.assert_frame_equal(
        result_default.pareto_points, result_unfiltered.pareto_points
    )


def test_sandwiching_single_objective():
    """Fewer than 2 active objectives: skipped like AUGMECON2 and Random
    Weighting, returning the payoff table's points."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=1)
    result = moo.solve(method="sandwiching")
    _approx_df(result, ["cost"], [(2112000,)])
    assert result.facets is None


@pytest.mark.parametrize("bounds_rel_tol", [0.0, 0.01, 0.1])
def test_sandwiching_degenerate_anchor_points_raise(bounds_rel_tol):
    """Redundant objectives (w = 2x) give start points that don't span all
    objectives: duplicates without a tolerance, coplanar points with one."""
    m = Container()
    x, y, cap = _two_var_model(m)
    moo = MultiObjectiveModel(
        container=m,
        objectives=[
            Objective(x, Sense.MAX),
            Objective(2 * x, Sense.MAX, name="w"),
            Objective(y, Sense.MAX),
        ],
        equations=[cap],
        problem=Problem.LP,
    )
    with pytest.raises(ValidationError, match="don't span all active objectives"):
        moo.solve(
            method="sandwiching",
            moo_options=MultiObjectiveOptions(bounds_rel_tol=bounds_rel_tol),
        )


def test_sandwiching_savepoint(tmp_path):
    """One GDX per returned point, named like every other method's
    savepoints."""
    m = Container()
    moo = _two_var_moo(m)
    moo.solve(
        method="sandwiching",
        moo_options=MultiObjectiveOptions(savepoint=True, savepoint_dir=str(tmp_path)),
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "sandwiching_0.gdx",
        "sandwiching_1.gdx",
    ]


def test_sandwiching_gap_range():
    """gap values outside [0, 1] are rejected."""
    SandwichingOptions(gap=0)
    with pytest.raises(PydanticValidationError):
        SandwichingOptions(gap=-0.01)
    with pytest.raises(PydanticValidationError):
        SandwichingOptions(gap=1.01)


# ============================================================================
# Objective accepts a Variable, Expression, Operation, or MathOp
# ============================================================================


def test_objective_accepts_expression():
    """A plain Expression (e.g. `x - y`) can be used as an objective."""
    m = Container()
    x, y, cap = _two_var_model(m)
    moo = MultiObjectiveModel(
        container=m,
        objectives=[Objective(x - y, Sense.MAX, name="diff")],
        equations=[cap],
        problem=Problem.LP,
    )
    result = moo.solve(method="lexicographic")
    _approx_df(result, ["diff"], [(10,)])


def test_objective_accepts_operation():
    """An Operation (e.g. `Sum` over a domain) is auto-materialized the
    same way as a plain Expression."""
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    c = Parameter(m, "c", domain=i, records=[("i1", 2.0), ("i2", 3.0)])
    x = Variable(m, "x", domain=i, type="Positive")
    cap = Equation(m, "cap", domain=i, definition=x[i] <= 10)
    moo = MultiObjectiveModel(
        container=m,
        objectives=[Objective(Sum(i, c[i] * x[i]), Sense.MAX, name="total")],
        equations=[cap],
        problem=Problem.LP,
    )
    result = moo.solve(method="lexicographic")
    _approx_df(result, ["total"], [(50,)])


def test_objective_accepts_mathop():
    """A MathOp (e.g. `math.sqrt`) is auto-materialized the same way;
    needs an NLP problem type since it's nonlinear."""
    m = Container()
    x = Variable(m, "x", type="Positive")
    cap = Equation(m, "cap", definition=x <= 100)
    moo = MultiObjectiveModel(
        container=m,
        objectives=[Objective(math.sqrt(x), Sense.MAX, name="root")],
        equations=[cap],
        problem=Problem.NLP,
    )
    result = moo.solve(method="lexicographic")
    _approx_df(result, ["root"], [(10,)])


def test_objective_wrong_type_raises():
    """A completely unsupported type (e.g. a Parameter) raises a TypeError
    naming every type Objective actually accepts."""
    m = Container()
    c = Parameter(m, "c", records=5)
    with pytest.raises(TypeError, match="Variable, Expression, Operation, or MathOp"):
        Objective(c, Sense.MAX, name="bad")


def test_objective_expression_requires_name():
    """`name` is required whenever `expression` isn't a plain Variable."""
    m = Container()
    x = Variable(m, "x", type="Positive")
    y = Variable(m, "y", type="Positive")
    with pytest.raises(ValidationError, match="`name` is required"):
        Objective(x + y, Sense.MAX)


def test_objective_label_need_not_be_a_valid_symbol_name():
    """The label is only the result column; the generated variable is named
    independently, so labels that aren't valid GAMS names work."""
    m = Container()
    x, y, cap = _two_var_model(m)
    label = "CO2 emission (t)"
    moo = MultiObjectiveModel(
        container=m,
        objectives=[Objective(x - y, Sense.MAX, name=label)],
        equations=[cap],
        problem=Problem.LP,
    )
    _approx_df(moo.solve(method="lexicographic"), [label], [(10,)])


def test_reusing_expression_objective_same_container():
    """The same Objective can be reused in a second MultiObjectiveModel on the
    same container; each model solves its own problem."""
    m = Container()
    x, y, cap = _two_var_model(m)
    tight_cap = Equation(m, "tight_cap", definition=x + y <= 4)
    shared = Objective(x - y, Sense.MAX, name="diff")
    moo1 = MultiObjectiveModel(
        container=m, objectives=[shared], equations=[cap], problem=Problem.LP
    )
    moo2 = MultiObjectiveModel(
        container=m, objectives=[shared], equations=[tight_cap], problem=Problem.LP
    )
    _approx_df(moo1.solve(method="lexicographic"), ["diff"], [(10,)])
    _approx_df(moo2.solve(method="lexicographic"), ["diff"], [(4,)])


def test_objective_is_frozen():
    """Objective is immutable - reassigning `expression` raises instead of
    silently doing nothing to already-built models."""
    m = Container()
    x = Variable(m, "x", type="Positive")
    y = Variable(m, "y", type="Positive")
    obj = Objective(x - y, Sense.MAX, name="diff")
    with pytest.raises(FrozenInstanceError):
        obj.expression = x + y


def test_objective_equality_is_by_identity():
    """Objective compares/hashes by identity - plain dataclass field
    comparison would try `==` on `expression` itself, which for a
    Variable/Expression builds a GAMS equation rather than a bool."""
    m = Container()
    x = Variable(m, "x", type="Positive")
    obj1 = Objective(x, Sense.MAX, name="a")
    obj2 = Objective(x, Sense.MAX, name="a")
    assert obj1 == obj1
    assert obj1 != obj2
    assert len({obj1, obj2}) == 2


# ============================================================================
# General options and validation
# ============================================================================


def test_wrong_method_options_type_raises():
    """Passing the wrong options class for the chosen method is an error."""
    m = Container()
    moo = _two_var_moo(m)
    with pytest.raises(TypeError, match="requires Augmecon2Options"):
        moo.solve(method="augmecon2", method_options=RandomWeightingOptions())


@pytest.mark.parametrize(
    ("method", "method_options"),
    [
        ("payoff", None),
        ("lexicographic", None),
        ("augmecon2", Augmecon2Options(gridpoints=3)),
        ("randomweighting", RandomWeightingOptions(iterations=10)),
        ("sandwiching", None),
    ],
)
def test_savepoints_attribute(tmp_path, method, method_options):
    """`savepoints` holds the absolute path of each row's savepoint file, in
    row order."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(
        method=method,
        method_options=method_options,
        moo_options=MultiObjectiveOptions(savepoint=True, savepoint_dir=str(tmp_path)),
    )
    assert result.savepoints is not None
    assert len(result.savepoints) == len(result.pareto_points)
    for r, path in enumerate(result.savepoints):
        assert path.is_absolute()
        solution = Container(load_from=str(path))
        assert solution["x"].toValue() == pytest.approx(
            result.pareto_points["x"].iloc[r]
        )


def test_savepoints_attribute_without_savepoint():
    m = Container()
    moo = _two_var_moo(m)
    assert moo.solve(method="payoff").savepoints is None


def test_savepoints_attribute_ignores_files_of_earlier_runs(tmp_path):
    """Files of an earlier run with more points stay in the directory, but
    `savepoints` lists only the files of the current run."""
    m = Container()
    moo = _two_var_moo(m)
    options = MultiObjectiveOptions(
        savepoint=True, savepoint_dir=str(tmp_path), savepoint_filename="run"
    )
    moo.solve(
        method="augmecon2",
        method_options=Augmecon2Options(gridpoints=3),
        moo_options=options,
    )
    result = moo.solve(method="lexicographic", moo_options=options)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "run_0.gdx",
        "run_1.gdx",
        "run_2.gdx",
    ]
    assert result.savepoints == [tmp_path.resolve() / "run_0.gdx"]


def test_savepoint_naming(tmp_path):
    """Savepoints are named `<savepoint_filename>_<row>.gdx`, and the file for
    row r holds the solution of the Pareto point in row r."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(
        method="augmecon2",
        method_options=Augmecon2Options(gridpoints=3),
        moo_options=MultiObjectiveOptions(
            savepoint=True, savepoint_dir=str(tmp_path), savepoint_filename="custom"
        ),
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "custom_0.gdx",
        "custom_1.gdx",
        "custom_2.gdx",
    ]
    for r, x_level in enumerate(result.pareto_points["x"]):
        solution = Container(load_from=str(tmp_path / f"custom_{r}.gdx"))
        assert solution["x"].toValue() == pytest.approx(x_level)


def test_savepoint_default_dir_and_empty_filename(tmp_path, monkeypatch):
    """Without `savepoint_dir`, savepoints go to the current working
    directory; an empty `savepoint_filename` leaves just the row number."""
    monkeypatch.chdir(tmp_path)
    m = Container()
    moo = _two_var_moo(m)
    moo.solve(
        method="augmecon2",
        method_options=Augmecon2Options(gridpoints=3),
        moo_options=MultiObjectiveOptions(savepoint=True, savepoint_filename=""),
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0.gdx", "1.gdx", "2.gdx"]


def test_objective_string_sense():
    """Objective accepts "max"/"min" strings as well as Sense."""
    m = Container()
    x, y, cap = _two_var_model(m)
    moo = MultiObjectiveModel(
        container=m,
        objectives=[Objective(x, "max"), Objective(y, "max", name="y")],
        equations=[cap],
        problem=Problem.LP,
    )
    result = moo.solve(method="lexicographic")
    _approx_df(result, ["x", "y"], [(10, 0)])


def test_invalid_objective_sense_raises():
    """Only "min"/"max" (or the matching Sense members) are valid."""
    m = Container()
    x = Variable(m, "x", type="Positive")
    with pytest.raises(ValueError, match="Allowed sense values"):
        Objective(x, "maximize")
    with pytest.raises(ValueError, match="Allowed sense values"):
        Objective(x, Sense.FEASIBILITY)


@pytest.mark.parametrize(
    "names",
    [
        ("same", "same"),  # two explicit names clash
        ("y", None),  # explicit name clashes with the other's variable name
    ],
)
def test_duplicate_objective_names_raise(names):
    m = Container()
    x, y, cap = _two_var_model(m)
    with pytest.raises(ValidationError, match="distinct `name` to each Objective"):
        MultiObjectiveModel(
            container=m,
            objectives=[
                Objective(x, Sense.MAX, name=names[0]),
                Objective(y, Sense.MAX, name=names[1]),
            ],
            equations=[cap],
            problem=Problem.LP,
        )


@pytest.mark.parametrize(
    ("method", "method_options"),
    [
        ("payoff", None),
        ("lexicographic", None),
        ("augmecon2", Augmecon2Options(gridpoints=3)),
        ("randomweighting", RandomWeightingOptions(iterations=5)),
        ("sandwiching", None),
    ],
)
def test_internal_symbols_do_not_rely_on_python_variable_names(
    set_options, method, method_options
):
    """Every symbol MOO creates internally is explicitly named, so solving
    works even when names may only come from Python variable names."""
    set_options({"USE_PY_VAR_NAME": "yes"})
    m = Container()
    x, y, cap = _two_var_model(m)
    moo = MultiObjectiveModel(
        container=m,
        name="moo",
        objectives=[Objective(x - y, Sense.MAX, name="diff"), Objective(y, Sense.MAX)],
        equations=[cap],
        problem=Problem.LP,
    )
    moo.solve(method=method, method_options=method_options)


def test_invalid_problem_raises_at_construction():
    m = Container()
    x, y, cap = _two_var_model(m)
    with pytest.raises(ValueError, match="Allowed problem types"):
        MultiObjectiveModel(
            container=m,
            objectives=[Objective(x, Sense.MAX), Objective(y, Sense.MAX, name="y")],
            equations=[cap],
            problem="nonsense",
        )


def test_name_auto_generated_when_omitted():
    """MultiObjectiveModel gets a unique auto-generated name when `name`
    is omitted, same as Model does."""
    m = Container()
    first, second = _two_var_moo(m), _two_var_moo(m)
    assert first.name.startswith("moo")
    assert second.name.startswith("moo")
    assert first.name != second.name


def test_container_from_context_manager():
    """Like Model, `container` falls back to the enclosing `with Container()`."""
    with Container() as m:
        x, y, cap = _two_var_model(m)
        moo = MultiObjectiveModel(
            objectives=[Objective(x, Sense.MAX), Objective(y, Sense.MAX)],
            equations=[cap],
            problem=Problem.LP,
        )
        assert moo.container is m


def test_missing_container_raises():
    m = Container()
    x, _, _ = _two_var_model(m)
    with pytest.raises(ValidationError, match="missing required argument `container`"):
        MultiObjectiveModel(objectives=[Objective(x, Sense.MAX)])


@pytest.mark.parametrize("objectives", [None, [], "x", ["not an Objective"]])
def test_invalid_objectives_raise(objectives):
    m = Container()
    x, _, _ = _two_var_model(m)
    if objectives == "x":
        objectives = [x]
    with pytest.raises((ValidationError, TypeError)):
        MultiObjectiveModel(m, objectives=objectives)


def test_indexed_objective_raises():
    """Objectives must be scalar."""
    m = Container()
    i = Set(m, "i", records=["a", "b"])
    v = Variable(m, "v", domain=i)
    with pytest.raises(ValidationError, match="must be scalar"):
        Objective(v, Sense.MAX)
    with pytest.raises(ValidationError, match="must be scalar"):
        Objective(2 * v, Sense.MAX, name="indexed")


@pytest.mark.requires_solvers("xpress")
@pytest.mark.parametrize("fallback_solver", ["xpress", ["xpress"], {"xpress": None}])
def test_fallback_solver_runs_with_defaults(fallback_solver):
    """The primary solver's options are not passed to the fallback solver:
    CPLEX stops at its iteration limit, XPRESS takes over with its defaults."""
    m = Container()
    moo = _two_var_moo(m)
    result = moo.solve(
        method="payoff",
        solver="cplex",
        solver_options={"lpmethod": 1, "itlim": 0},
        moo_options=MultiObjectiveOptions(fallback_solver=fallback_solver),
    )
    _approx_df(result, ["x", "y"], [(10, 0), (0, 10)], index=["x", "y"])


@pytest.mark.requires_solvers("xpress")
def test_fallback_solver_options_per_solver():
    """Options given per fallback solver reach that solver: an iteration
    limit of 0 makes XPRESS fail as well."""
    m = Container()
    moo = _two_var_moo(m)
    with pytest.raises(GamspyException, match="No solver succeeded"):
        moo.solve(
            method="payoff",
            solver="cplex",
            solver_options={"itlim": 0},
            moo_options=MultiObjectiveOptions(
                fallback_solver={"xpress": {"lpIterLimit": 0}}
            ),
        )


def test_wrong_moo_options_type_raises():
    m = Container()
    moo = _two_var_moo(m)
    with pytest.raises(TypeError, match="must be a MultiObjectiveOptions"):
        moo.solve(method="payoff", moo_options={"debug": 1})


@pytest.mark.parametrize(
    "options",
    [
        {"iterations": 2.5},
        {"iterations": 0},
        {"iterations": -1},
        {"time_limit": 0},
        {"time_limit": -1},
    ],
)
def test_invalid_random_weighting_options_raise(options):
    with pytest.raises(PydanticValidationError):
        RandomWeightingOptions(**options)


def test_invalid_sandwiching_time_limit_raises():
    with pytest.raises(PydanticValidationError):
        SandwichingOptions(time_limit=-1)


def _three_objective_lp(m: Container) -> MultiObjectiveModel:
    x = Variable(m, "x", type="Positive")
    y = Variable(m, "y", type="Positive")
    z = Variable(m, "z", type="Positive")
    equations = [
        Equation(m, "e1", definition=x + y + z <= 10),
        Equation(m, "e2", definition=x + 2 * y <= 14),
        Equation(m, "e3", definition=2 * x + z <= 15),
    ]
    return MultiObjectiveModel(
        m,
        objectives=[
            Objective(x, Sense.MAX),
            Objective(y, Sense.MAX),
            Objective(z + 0.1 * x, Sense.MAX, name="w"),
        ],
        equations=equations,
        problem=Problem.LP,
    )


def test_payoff_points_are_actual_solutions_with_tolerance(tmp_path):
    """With `bounds_rel_tol > 0`, the payoff points are each chain's
    solution, matching the savepoints, and `min`/`max` span them and each
    objective's single-objective optimum."""
    m = Container()
    moo = _three_objective_lp(m)
    result = moo.solve(
        method="payoff",
        moo_options=MultiObjectiveOptions(
            bounds_rel_tol=0.1, savepoint=True, savepoint_dir=str(tmp_path)
        ),
    )
    expected = [(6.75, 2.925, 1.0), (0.411111, 6.3, 3.33), (1.0, 0.1, 9.0)]
    _approx_df(result, ["x", "y", "w"], expected, index=["x", "y", "w"])
    _approx_series(result.max, ["x", "y", "w"], [7.5, 7.0, 10.0])
    for r, (x_level, y_level, _) in enumerate(expected):
        solution = Container(load_from=str(tmp_path / f"payoff_{r}.gdx"))
        assert solution["x"].toValue() == pytest.approx(x_level, abs=1e-5)
        assert solution["y"].toValue() == pytest.approx(y_level, abs=1e-5)


def test_user_bounds_on_objective_variables_are_respected():
    """Bounds the user set on an objective variable act as constraints and
    are unchanged after solving."""
    m = Container()
    x, y, cap = _two_var_model(m)
    x.up = 8
    y.up = 6
    moo = MultiObjectiveModel(
        m,
        objectives=[Objective(x, Sense.MAX), Objective(y, Sense.MAX)],
        equations=[cap],
        problem=Problem.LP,
    )
    for _ in range(2):
        result = moo.solve(method="payoff")
        _approx_df(result, ["x", "y"], [(8, 2), (4, 6)], index=["x", "y"])
    assert x.records["upper"].iloc[0] == 8
    assert y.records["upper"].iloc[0] == 6


@pytest.mark.parametrize(
    ("method", "method_options"),
    [
        ("payoff", None),
        ("lexicographic", None),
        ("augmecon2", Augmecon2Options(gridpoints=3)),
        ("randomweighting", RandomWeightingOptions(iterations=5)),
        ("sandwiching", None),
    ],
)
def test_solve_leaves_no_symbols_behind(method, method_options):
    """Neither creating a MultiObjectiveModel nor solving it leaves symbols
    in the container, so a model built afterwards from `m.getEquations()`
    gets the same results as without MOO."""
    m = Container()
    x, y, cap = _two_var_model(m)
    x.up = 8
    y.up = 6
    symbols = set(m.data)
    models = set(m.models)
    moo = MultiObjectiveModel(
        m,
        objectives=[Objective(x - y, Sense.MAX, name="diff"), Objective(y, Sense.MAX)],
        equations=[cap],
        problem=Problem.LP,
    )
    assert set(m.data) == symbols
    assert len(moo.equations) == 1
    assert moo.equations[0] is cap
    for _ in range(2):
        moo.solve(method=method, method_options=method_options)
        assert set(m.data) == symbols
        assert set(m.models) == models

    for sense, objective, expected in [
        (Sense.MAX, x, 8),
        (Sense.MIN, x, 0),
        (Sense.MAX, y, 6),
        (Sense.MIN, y, 0),
    ]:
        later = Model(
            m,
            equations=m.getEquations(),
            problem="LP",
            sense=sense,
            objective=objective + 0,
        )
        later.solve()
        assert later.objective_value == pytest.approx(expected)


def test_failed_solve_leaves_no_state_behind():
    """A solve that fails midway leaves no frozen model and no fixed bounds
    behind; the container stays usable."""
    m = Container()
    x, _, cap = _two_var_model(m)
    z = Variable(m, "z")
    moo = MultiObjectiveModel(
        m,
        objectives=[Objective(x, Sense.MAX), Objective(z, Sense.MIN)],
        equations=[cap],
        problem=Problem.LP,
    )
    with pytest.raises(GamspyException):
        moo.solve(method="lexicographic")
    assert not m._frozen_modifiables
    later = Model(m, equations=[cap], problem="LP", sense=Sense.MIN, objective=x + 0)
    later.solve()
    assert later.objective_value == pytest.approx(0)


def test_random_weighting_leaves_global_rng_untouched():
    np.random.seed(1)
    expected = np.random.rand()
    np.random.seed(1)
    _two_var_moo(Container()).solve(
        method="randomweighting", method_options=RandomWeightingOptions(iterations=3)
    )
    assert np.random.rand() == expected


def test_scratch_savepoints_are_removed(tmp_path):
    """Only the final savepoint files remain, no per-iteration scratch files."""
    m = Container()
    moo = _two_var_moo(m)
    moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=10),
        moo_options=MultiObjectiveOptions(savepoint=True, savepoint_dir=str(tmp_path)),
    )
    # Scratch files are named <method>_<label>.gdx, incl. the payoff ones.
    assert not list(Path(m._process_directory).glob("randomweighting_*.gdx"))
    assert len(list(tmp_path.glob("randomweighting*.gdx"))) > 0


def test_scratch_savepoints_kept_with_debugging_level_keep(tmp_path):
    """With `debugging_level="keep"`, the scratch files stay, like the rest of
    the container's temporary files (moo.gms does the same with GAMS `keep`)."""
    m = Container(debugging_level="keep")
    moo = _two_var_moo(m)
    moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=10),
        moo_options=MultiObjectiveOptions(savepoint=True, savepoint_dir=str(tmp_path)),
    )
    scratch = {p.name for p in Path(m._process_directory).glob("randomweighting_*.gdx")}
    assert {"randomweighting_payoff_1.gdx", "randomweighting_payoff_2.gdx"} <= scratch
    assert len(scratch) > 2  # plus the main phase iterations
