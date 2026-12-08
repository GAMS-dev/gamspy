"""
Reference tests ported from GAMS's own moo1.949 test suite (date: October 2026).
GAMSPy-only tests with no moo1.949 counterpart live separately in
test_multi_objective.py.

Not ported yet: AUGMECON2 `parallel_jobs` (not implemented), the `min`/`max`
payoff-table override (not implemented).

Functions/sections below follow moo1.949's own top-to-bottom order so this
file can be read side-by-side with it; gaps are called out with a one-line
comment at the point they'd otherwise appear.
"""

from __future__ import annotations

import itertools
import logging
import platform

import pandas as pd
import pytest
from pydantic import ValidationError as PydanticValidationError

from gamspy import (
    Augmecon2Options,
    Container,
    Equation,
    MultiObjectiveModel,
    MultiObjectiveOptions,
    Objective,
    Options,
    Ord,
    Parameter,
    Problem,
    RandomWeightingOptions,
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


TOL = 1e-3


def _approx_df(result, columns, expected, index=None, tol=TOL):
    """Assert `result.pareto_points` matches `expected` (list of row-tuples)
    in order, including its column names (and index labels, if given),
    within `tol`."""
    expected_df = pd.DataFrame(expected, columns=columns, index=index)
    pd.testing.assert_frame_equal(
        result.pareto_points,
        expected_df,
        check_exact=False,
        rtol=0,
        atol=tol,
        check_dtype=False,
    )


def _approx_series(series, labels, expected, tol=TOL):
    """Assert `series` (a `MultiObjectiveResult.min`/`.max`) matches
    `expected`, in order and within `tol`."""
    expected_series = pd.Series(expected, index=labels, name=series.name)
    pd.testing.assert_series_equal(
        series, expected_series, check_exact=False, rtol=0, atol=tol, check_dtype=False
    )


# ============================================================================
# Model builders
# ============================================================================


def _build_power_model(capacity, co2, nb_obj=3):
    """Power-generation model shared by epscm/moo02/moo02_zero_obj.
    `nb_obj`: 1 -> cost, 2 -> +CO2emission, 3 -> +endogenous."""
    m = Container()
    p = Set(m, "p", records=["Lignite", "Oil", "Gas", "RES"])
    i = Set(m, "i", records=["base", "middle", "peak"])
    pi_records = [
        ("Lignite", "base"),
        ("Lignite", "middle"),
        ("Oil", "middle"),
        ("Oil", "peak"),
        ("Gas", "base"),
        ("Gas", "middle"),
        ("Gas", "peak"),
        ("RES", "base"),
        ("RES", "peak"),
    ]
    pi = Set(m, "pi", domain=[p, i], records=pi_records)
    es = Set(m, "es", domain=[p], records=["Lignite", "RES"])
    pheader = Set(m, "pheader", records=["capacity", "cost", "CO2emission"])
    cost = {"Lignite": 30.0, "Oil": 75.0, "Gas": 60.0, "RES": 90.0}
    pdata = Parameter(
        m,
        "pdata",
        domain=[pheader, p],
        records=(
            [("capacity", plant, capacity[plant]) for plant in capacity]
            + [("cost", plant, cost[plant]) for plant in cost]
            + [("CO2emission", plant, co2[plant]) for plant in co2]
        ),
    )
    ad = 64000
    df = Parameter(
        m, "df", domain=[i], records=[("base", 0.6), ("middle", 0.3), ("peak", 0.1)]
    )
    demand = Parameter(m, "demand", domain=[i])
    demand[i] = ad * df[i]

    cost_obj = Variable(m, "cost_obj", type="Free")
    x = Variable(m, "X", type="Positive", domain=[p, i])

    objcost = Equation(m, "objcost")
    objcost[...] = Sum(pi[p, i], pdata["cost", p] * x[p, i]) == cost_obj
    defcap = Equation(m, "defcap", domain=[p])
    defcap[p] = Sum(pi[p, i], x[p, i]) <= pdata["capacity", p]
    defdem = Equation(m, "defdem", domain=[i])
    defdem[i] = Sum(pi[p, i], x[p, i]) >= demand[i]

    equations = [objcost, defcap, defdem]
    objectives = [Objective(cost_obj, Sense.MIN, name="cost")]

    if nb_obj >= 2:
        co2_obj = Variable(m, "co2_obj", type="Free")
        objco2 = Equation(m, "objco2")
        objco2[...] = Sum(pi[p, i], pdata["CO2emission", p] * x[p, i]) == co2_obj
        equations.append(objco2)
        objectives.append(Objective(co2_obj, Sense.MIN, name="CO2emission"))
    if nb_obj >= 3:
        es_obj = Variable(m, "es_obj", type="Free")
        objes = Equation(m, "objes")
        objes[...] = Sum(pi[p, i].where[es[p]], x[p, i]) == es_obj
        equations.append(objes)
        objectives.append(Objective(es_obj, Sense.MAX, name="endogenous"))

    return MultiObjectiveModel(
        container=m,
        name="example",
        equations=equations,
        objectives=objectives,
        problem=Problem.LP,
    )


_MOO02_CAPACITY = {"Lignite": 61000.0, "Oil": 25000.0, "Gas": 42000.0, "RES": 20000.0}
_MOO02_CO2 = {"Lignite": 1.44, "Oil": 0.72, "Gas": 0.45, "RES": 0.0}
_EPSCM_CAPACITY = {"Lignite": 31000.0, "Oil": 15000.0, "Gas": 22000.0, "RES": 10000.0}


def _zero_obj_co2(co2_lignite):
    """moo02_zero_obj's CO2emission column: only Lignite is parametrized."""
    return {"Lignite": co2_lignite, "Oil": 0.0, "Gas": 0.0, "RES": 0.0}


# fmt: off
_EPSCMMIP_C_K1 = [
    21, 69, 26, 92, 77, 30, 96, 80, 60, 61, 52, 92, 19, 10, 63, 34, 100,
    60, 11, 12, 37, 100, 74, 17, 60, 69, 49, 69, 49, 59, 17, 21, 74, 85,
    83, 41, 29, 63, 56, 38, 66, 92, 25, 84, 89, 21, 46, 94, 96, 92
]
_EPSCMMIP_C_K2 = [
    24, 92, 53, 25, 10, 31, 83, 34, 64, 69, 95, 40, 59, 87, 13, 94, 53, 52,
    61, 53, 78, 34, 89, 32, 28, 56, 52, 40, 41, 59, 35, 96, 72, 55, 100, 44,
    90, 66, 59, 22, 72, 25, 36, 16, 56, 91, 61, 56, 66, 53,
]
_EPSCMMIP_A_I1 = [
    84, 49, 68, 20, 97, 74, 60, 30, 13, 95, 19, 41, 17, 95, 73, 12, 66, 55,
    75, 20, 56, 80, 59, 66, 25, 70, 95, 96, 62, 74, 31, 59, 21, 85, 45, 97,
    23, 53, 51, 95, 58, 68, 62, 45, 83, 82, 47, 15, 52, 72
]
_EPSCMMIP_A_I2 = [
    19, 96, 93, 64, 72, 91, 32, 96, 44, 76, 69, 82, 51, 38, 52, 22, 83, 27,
    70, 56, 29, 89, 86, 48, 13, 95, 66, 94, 16, 44, 67, 90, 48, 29, 90, 54,
    77, 28, 100, 86, 51, 62, 40, 54, 21, 55, 50, 62, 51, 77
]
# fmt: on


def _build_epscmmip_model():
    """epscmmip model from the GAMS model library."""
    m = Container()
    j = Set(m, "j", records=[f"j{x}" for x in range(1, 51)])
    x = Variable(m, "X", domain=[j], type="Binary")
    z1 = Variable(m, "Z_k1", type="Free")
    z2 = Variable(m, "Z_k2", type="Free")

    c1 = Parameter(m, "c1", domain=[j], records=list(zip(j.toList(), _EPSCMMIP_C_K1)))
    c2 = Parameter(m, "c2", domain=[j], records=list(zip(j.toList(), _EPSCMMIP_C_K2)))
    a1 = Parameter(m, "a1", domain=[j], records=list(zip(j.toList(), _EPSCMMIP_A_I1)))
    a2 = Parameter(m, "a2", domain=[j], records=list(zip(j.toList(), _EPSCMMIP_A_I2)))

    objfun1 = Equation(m, "objfun1")
    objfun1[...] = Sum(j, c1[j] * x[j]) == z1
    objfun2 = Equation(m, "objfun2")
    objfun2[...] = Sum(j, c2[j] * x[j]) == z2
    con1 = Equation(m, "con1")
    con1[...] = Sum(j, a1[j] * x[j]) <= 1445
    con2 = Equation(m, "con2")
    con2[...] = Sum(j, a2[j] * x[j]) <= 1502.5

    objectives = [
        Objective(z1, Sense.MAX, name="k1"),
        Objective(z2, Sense.MAX, name="k2"),
    ]
    return MultiObjectiveModel(
        container=m,
        name="example",
        equations=m.getEquations(),
        objectives=objectives,
        problem=Problem.MIP,
    )


# fmt: off
_MOO01_A_J1 = [
    18, 56, 30, 35, 7, 100, 100, 14, 16, 67, 36, 14, 59, 24, 78, 12, 17, 27,
    60, 63, 42, 32, 34, 65, 77, 67, 63, 9, 65, 4, 8, 53, 18, 59, 39, 25, 14,
    38, 31, 75, 21, 27, 16, 34, 33, 100, 38, 40, 12, 6
]
_MOO01_A_J2 = [
    85, 31, 23, 86, 51, 58, 77, 64, 26, 44, 36, 16, 84, 67, 31, 51, 88, 29,
    73, 47, 12, 5, 19, 57, 30, 76, 29, 11, 55, 80, 18, 76, 4, 63, 36, 25, 94,
    79, 13, 7, 1, 50, 18, 32, 97, 37, 78, 92, 74, 58
]
_MOO01_2OBJ_C_K1 = [
    6, 41, 63, 40, 16, 43, 39, 27, 19, 8, 11, 33, 12, 52, 79, 60, 37, 68, 16,
    53, 99, 68, 94, 30, 25, 74, 16, 19, 77, 39, 85, 98, 19, 55, 74, 49, 50, 2,
    46, 19, 3, 7, 84, 3, 96, 60, 65, 47, 81, 40
]
_MOO01_2OBJ_C_K2 = [
    1, 52,
    23, 28, 94, 14, 38, 95, 30, 41, 39, 20, 60, 5, 95, 61, 60, 51, 66, 13, 23,
    78, 21, 20, 65, 9, 44, 70, 16, 70, 62, 3, 9, 13, 12, 80, 54, 55, 98, 17,
    18, 2, 61, 20, 34, 26, 16, 40, 55, 56
]
_MOO01_2OBJ_B = [1175.0, 437.5]
_MOO01_3OBJ_C_K1 = [
    6, 52, 40, 94, 39, 95, 8, 39, 12, 5, 60, 60, 16, 13, 68, 21, 25, 9, 19, 16,
    85, 3, 55, 12, 50, 55, 19, 18, 84, 20, 60, 16, 81, 56, 1, 34, 12, 17, 92,
    37, 4, 51, 5, 75, 12, 99, 71, 62, 6, 23
]
_MOO01_3OBJ_C_K2 = [
    1, 63,
    28, 43, 38, 19, 41, 33, 60, 79, 61, 68, 66, 99, 78, 30, 65, 16, 70, 39, 62, 19,
    13, 49, 54, 46, 17, 7, 61, 96, 26, 47, 55, 94, 95, 99, 100, 65, 91, 67, 85, 30,
    78, 73, 98, 86, 71, 6, 70, 82
]
_MOO01_3OBJ_C_K3 = [
    41, 23, 16, 14, 27, 30, 11, 20, 52, 95, 37, 51, 53, 23, 94, 20, 74, 44, 77, 70,
    98, 9, 74, 80, 2, 98, 3, 2, 3, 34, 65, 40, 40, 35, 58, 77, 59, 35, 2, 60, 94, 50,
    54, 64, 71, 63, 80, 49, 20, 100
]
_MOO01_3OBJ_B = [950.0, 900.0]
# fmt: on


def _build_moo01_model(nb_obj=2):
    """moo01 model from the GAMS model library.
    `nb_obj`: 2 or 3 - only these two have captured reference data.
    """
    m = Container()
    i = Set(m, "i", records=[f"i{n}" for n in range(1, 51)])

    a_j1 = Parameter(m, "a_j1", domain=[i], records=list(zip(i.toList(), _MOO01_A_J1)))
    a_j2 = Parameter(m, "a_j2", domain=[i], records=list(zip(i.toList(), _MOO01_A_J2)))

    if nb_obj == 2:
        c_data = [_MOO01_2OBJ_C_K1, _MOO01_2OBJ_C_K2]
        b_data = _MOO01_2OBJ_B
    else:
        c_data = [_MOO01_3OBJ_C_K1, _MOO01_3OBJ_C_K2, _MOO01_3OBJ_C_K3]
        b_data = _MOO01_3OBJ_B
    c_params = [
        Parameter(
            m, f"c_k{k + 1}", domain=[i], records=list(zip(i.toList(), c_data[k]))
        )
        for k in range(nb_obj)
    ]

    x = Variable(m, "X", domain=[i], type="Binary")

    con_j1 = Equation(m, "con_j1")
    con_j1[...] = Sum(i, a_j1[i] * x[i]) <= b_data[0]
    con_j2 = Equation(m, "con_j2")
    con_j2[...] = Sum(i, a_j2[i] * x[i]) <= b_data[1]

    objectives = [
        Objective(Sum(i, c_params[k][i] * x[i]), Sense.MAX, name=f"k{k + 1}")
        for k in range(nb_obj)
    ]
    return MultiObjectiveModel(
        container=m,
        name="example",
        equations=[con_j1, con_j2],
        objectives=objectives,
        problem=Problem.MIP,
    )


def _build_simple_moo_model(infeasible=False):
    """Simple LP model."""
    m = Container()
    n = Set(m, "n", records=["n1", "n2"])
    x = Variable(m, "X", domain=[n], type="Positive")
    z1 = Variable(m, "Z_i1", type="Free")
    z2 = Variable(m, "Z_i2", type="Free")

    c1 = Parameter(m, "c1", domain=[n], records=[("n1", 3.0), ("n2", -2.0)])
    c2 = Parameter(m, "c2", domain=[n], records=[("n1", -1.0), ("n2", 2.0)])

    a_rows = {
        "m1": (-4.0, -8.0),
        "m2": (3.0, -6.0),
        "m3": (4.0, -2.0),
        "m4": (1.0, 0.0),
        "m5": (-1.0, 3.0),
        "m6": (-2.0, 4.0),
        "m7": (-6.0, 3.0),
    }
    b = {
        "m1": -8.0,
        "m2": 6.0,
        "m3": 14.0,
        "m4": 6.0,
        "m5": 15.0,
        "m6": 18.0,
        "m7": 9.0,
    }

    obj1 = Equation(m, "obj1")
    obj1[...] = z1 == Sum(n, c1[n] * x[n])
    obj2 = Equation(m, "obj2")
    obj2[...] = z2 == Sum(n, c2[n] * x[n])

    for name, (a1, a2) in a_rows.items():
        eq = Equation(m, f"const_{name}")
        eq[...] = a1 * x["n1"] + a2 * x["n2"] <= b[name]

    if infeasible:
        infes = Equation(m, "infes")
        infes[...] = x["n1"] + x["n2"] >= 1000

    objectives = [
        Objective(z1, Sense.MIN, name="i1"),
        Objective(z2, Sense.MIN, name="i2"),
    ]
    return MultiObjectiveModel(
        container=m,
        name="example",
        equations=m.getEquations(),
        objectives=objectives,
        problem=Problem.LP,
    )


def _build_simple_moo_nlp_model():
    """Simple NLP model."""
    m = Container()
    x1 = Variable(m, "x1", type="Positive")
    x2 = Variable(m, "x2", type="Positive")
    z1 = Variable(m, "Z_k1", type="Free")
    z2 = Variable(m, "Z_k2", type="Free")

    obj1 = Equation(m, "obj1")
    obj1[...] = z1 == x1**2 + x2**2
    obj2 = Equation(m, "obj2")
    obj2[...] = z2 == (x1 - 1) ** 2 + x2**2
    sum_constr = Equation(m, "sum_constr")
    sum_constr[...] = x1 + x2 <= 1

    objectives = [
        Objective(z1, Sense.MIN, name="k1"),
        Objective(z2, Sense.MIN, name="k2"),
    ]
    return MultiObjectiveModel(
        container=m,
        name="example_nlp",
        equations=m.getEquations(),
        objectives=objectives,
        problem=Problem.NLP,
    )


# ============================================================================
# Error conditions
# ============================================================================


def test_empty_objective_set_raises():
    """moo1.949 lines 470-473."""
    m = Container()
    with pytest.raises(ValidationError):
        MultiObjectiveModel(
            container=m, equations=[], objectives=[], problem=Problem.LP
        )


def test_unknown_method_raises():
    """moo1.949 lines 475-478."""
    moo = _build_simple_moo_model()
    with pytest.raises(NotImplementedError):
        moo.solve(method="XY")


def test_equality_rel_tol_over_one_raises():
    """moo1.949 lines 480-483."""
    with pytest.raises(PydanticValidationError):
        MultiObjectiveOptions(equality_rel_tol=1.1)


def test_bounds_rel_tol_over_one_raises():
    """moo1.949 lines 485-488."""
    with pytest.raises(PydanticValidationError):
        MultiObjectiveOptions(bounds_rel_tol=1.1)


def test_grid_too_small_raises():
    """moo1.949 lines 490-493: gridpoints too large relative to
    equality_rel_tol."""
    moo = _build_simple_moo_model()
    with pytest.raises(ValidationError):
        moo.solve(
            method="epsconstraint",
            moo_options=MultiObjectiveOptions(equality_rel_tol=0.1),
            method_options=Augmecon2Options(gridpoints=1000),
        )


@pytest.mark.requires_solvers("xpress")
def test_infeasible_payoff_raises(caplog):
    """moo1.949 lines 495-497: infeasible model, fallback_solver exhausted."""
    moo = _build_simple_moo_model(infeasible=True)
    with (
        caplog.at_level(logging.WARNING, logger="MULTI-OBJECTIVE"),
        pytest.raises(GamspyException, match="No solver succeeded"),
    ):
        moo.solve(
            method="epsconstraint",
            moo_options=MultiObjectiveOptions(fallback_solver="XPRESS"),
            method_options=Augmecon2Options(gridpoints=3),
        )
    assert "Retrying with fallback solver 'XPRESS'" in caplog.text


# ============================================================================
# EpsConstraint
# ============================================================================


def test_epscm_base():
    """moo1.949 lines 504-572: epscm.gms, EpsConstraint, gridpoints=11."""
    moo = _build_power_model(_EPSCM_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=11),
    )
    expected = [
        (3075000, 62460, 31000),
        (3078000, 62316, 31200),
        (3099000, 61308, 32600),
        (3111000, 60732, 33400),
        (3120000, 60300, 34000),
        (3141000, 59292, 35400),
        (3147000, 59004, 35800),
        (3162000, 58284, 36800),
        (3183000, 57276, 38200),
        (3204000, 56268, 39600),
        (3219000, 55548, 40600),
        (3225000, 55260, 41000),
        (3315000, 53820, 39000),
        (3423000, 52092, 36600),
        (3531000, 50364, 34200),
        (3639000, 48636, 31800),
        (3747000, 46908, 29400),
        (3855000, 45180, 27000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_epscm_tolerances():
    """moo1.949 lines 575-610: bounds_rel_tol=equality_rel_tol=0.01."""
    moo = _build_power_model(_EPSCM_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(
        method="epsconstraint",
        moo_options=MultiObjectiveOptions(bounds_rel_tol=0.01, equality_rel_tol=0.01),
        method_options=Augmecon2Options(gridpoints=11),
    )
    expected = [
        (3224799.4125, 55269.6282, 40986.6275),
        (3360137.25, 53097.804, 37996.95),
        (3458912.25, 51517.404, 35801.95),
        (3557687.25, 49937.004, 33606.95),
        (3656462.25, 48356.604, 31411.95),
        (3755237.25, 46776.204, 29216.95),
        (3826762.5, 45631.8, 27627.5),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_epscmmip():
    """moo1.949 lines 613-697: epscmmip.gms, EpsConstraint, gridpoints=492."""
    moo = _build_epscmmip_model()
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=492),
    )
    expected = [
        (2103, 1529),
        (2090, 1531),
        (2089, 1577),
        (2087, 1588),
        (2079, 1589),
        (2075, 1635),
        (2070, 1636),
        (2062, 1662),
        (2059, 1694),
        (2038, 1708),
        (2029, 1715),
        (2028, 1716),
        (2015, 1730),
        (2009, 1735),
        (2003, 1755),
        (1993, 1761),
        (1987, 1769),
        (1982, 1772),
        (1975, 1773),
        (1973, 1808),
        (1956, 1827),
        (1931, 1857),
        (1893, 1902),
        (1862, 1909),
        (1830, 1914),
        (1826, 1917),
        (1822, 1929),
        (1814, 1949),
        (1783, 1965),
        (1755, 1969),
        (1742, 1986),
        (1711, 2002),
        (1639, 2003),
        (1636, 2012),
        (1547, 2020),
    ]
    _approx_df(result, ["k1", "k2"], expected)


def test_moo01_2obj():
    """moo1.949 lines 700-740: moo01.gms, EpsConstraint, 2 objectives,
    gridpoints=20."""
    moo = _build_moo01_model(nb_obj=2)
    result = moo.solve(
        method="epsconstraint", method_options=Augmecon2Options(gridpoints=20)
    )
    expected = [
        (1137, 783),
        (1130, 827),
        (1121, 876),
        (1105, 932),
        (1091, 946),
        (1088, 955),
        (1063, 990),
        (1049, 1004),
        (1030, 1024),
        (1005, 1037),
        (972, 1052),
        (956, 1062),
        (953, 1076),
    ]
    _approx_df(result, ["k1", "k2"], expected)


def test_moo01_3obj():
    """moo1.949 lines 743-793: moo01.gms, EpsConstraint, 3 objectives,
    gridpoints=5."""
    moo = _build_moo01_model(nb_obj=3)
    result = moo.solve(
        method="epsconstraint", method_options=Augmecon2Options(gridpoints=5)
    )
    expected = [
        (1479, 1283, 987),
        (1467, 1300, 1188),
        (1450, 1470, 1199),
        (1422, 1357, 1360),
        (1421, 1439, 1352),
        (1420, 1591, 1257),
        (1388, 1580, 1346),
        (1314, 1732, 1305),
        (1298, 1757, 1360),
        (1283, 1464, 1524),
        (1271, 1624, 1542),
        (1222, 1755, 1522),
        (1056, 1877, 1367),
        (1042, 1521, 1699),
    ]
    _approx_df(result, ["k1", "k2", "k3"], expected)


# moo1.949 lines 802-859: same model/data/result as test_moo01_3obj, just
# split across 2 parallel GAMS jobs via --PARALLEL_JOBS=2 - GAMSPy's
# AUGMECON2 has no parallel_jobs parameter yet; the
# result would be identical to test_moo01_3obj's.


def test_moo02_2obj_epsconstraint():
    """moo1.949 lines 861-885: moo02.gms, EpsConstraint, 2 objectives,
    gridpoints=5."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=2)
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=5),
    )
    expected = [
        (2112000, 85824),
        (2608090.909091, 69453),
        (3104181.818182, 53082),
        (3757875, 36711),
        (4470000, 20340),
    ]
    _approx_df(result, ["cost", "CO2emission"], expected)


def test_moo02_3obj_epsconstraint():
    """moo1.949 lines 888-938: moo02.gms, EpsConstraint, 3 objectives,
    gridpoints=5."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=5),
    )
    expected = [
        (2112000, 85824, 57600),
        (2356500, 87840, 65750),
        (2562272.727273, 70965, 42590.909091),
        (2651250, 70965, 50500),
        (2960625, 70965, 65750),
        (3073636.363636, 54090, 25545.454545),
        (3182812.5, 54090, 35250),
        (3354375, 54090, 50500),
        (3630000, 87840, 81000),
        (3736875, 37215, 22000),
        (3885937.5, 37215, 35250),
        (4470000, 20340, 20000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_moo02_zero_obj_2obj():
    """moo1.949 lines 941-961: moo02_zero_obj.gms, NBOBJ=2, CO2=1."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=2)
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=3),
    )
    expected = [(2112000, 57600), (2976000, 28800), (4170000, 0)]
    _approx_df(result, ["cost", "CO2emission"], expected)


def test_moo02_zero_obj_3obj():
    """moo1.949 lines 964-993: moo02_zero_obj.gms, NBOBJ=3, CO2=1."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=3)
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=3),
    )
    expected = [
        (2112000, 57600, 57600),
        (2925000, 30500, 30500),
        (3525000, 30500, 50500),
        (3630000, 61000, 81000),
        (4470000, 0, 20000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_moo02_zero_obj_co2_zero_2obj_filtered():
    """moo1.949 lines 996-1014: CO2=0, NBOBJ=2 - both objectives degenerate
    (0 active). Differs from moo.gms, which returns a single point: a
    skipped method returns the payoff table's points unfiltered."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=2)
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=3),
    )
    _approx_df(result, ["cost", "CO2emission"], [(2112000, 0), (2112000, 0)])


def test_moo02_zero_obj_co2_zero_2obj_unfiltered():
    """moo1.949 lines 1015-1034: same as above with filter_efficient=False;
    full-width columns match moo.gms here (0 active objectives)."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=2)
    result = moo.solve(
        method="epsconstraint",
        moo_options=MultiObjectiveOptions(filter_efficient=False),
        method_options=Augmecon2Options(gridpoints=3),
    )
    _approx_df(result, ["cost", "CO2emission"], [(2112000, 0), (2112000, 0)])


def test_moo02_zero_obj_co2_zero_3obj_filtered():
    """moo1.949 lines 1035-1055: CO2=0, NBOBJ=3 - CO2emission alone
    degenerate (2 active); full-width columns diverge from moo.gms here (2
    active, narrows there)."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=3)
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=3),
    )
    expected = [(2112000, 0, 57600), (2577000, 0, 69300), (3630000, 0, 81000)]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_moo02_zero_obj_co2_zero_3obj_unfiltered():
    """moo1.949 lines 1057-1081: same as above with filter_efficient=False.
    One row more than moo.gms (6 vs. 5): the anchor point of the constant
    CO2emission objective, (3630000, 0, 81000). When objectives are constant
    and at least two remain, moo.gms deletes their anchor points and columns
    (moo.gms:611-621); GAMSPy keeps both. All other rows match moo.gms."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=3)
    result = moo.solve(
        method="epsconstraint",
        moo_options=MultiObjectiveOptions(filter_efficient=False),
        method_options=Augmecon2Options(gridpoints=3),
    )
    expected = [
        (2112000, 0, 57600),
        (2112000, 0, 57600),
        (2577000, 0, 69300),
        (3630000, 0, 81000),
        (3630000, 0, 81000),
        (3630000, 0, 81000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_moo02_zero_obj_single_objective():
    """moo1.949 lines 1084-1099: NBOBJ=1 - only 'cost'."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=1)
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=3),
    )
    _approx_df(result, ["cost"], [(2112000,)])


def test_moo02_zero_obj_tolerances():
    """moo1.949 lines 1101-1163: NBOBJ=3, gridpoints=10,
    bounds_rel_tol=equality_rel_tol=0.05. The values differ from moo1.949,
    which takes each objective's worst value from its value right after it
    was optimized instead of the chains' solutions."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=3)
    result = moo.solve(
        method="epsconstraint",
        moo_options=MultiObjectiveOptions(bounds_rel_tol=0.05, equality_rel_tol=0.05),
        method_options=Augmecon2Options(gridpoints=10),
    )
    expected = [
        (2112000, 57600, 57600),
        (2276186.875, 52127.104167, 52127.104167),
        (2470449.375, 45651.6875, 45651.6875),
        (2502848.847375, 58602.520833, 66877.77886),
        (2512040.464958, 52127.104167, 59988.890499),
        (2891373.847375, 52127.104167, 66877.77886),
        (2900565.464958, 45651.6875, 59988.890499),
        (3082423.814125, 39176.270833, 53100.002137),
        (3122848.799875, 58602.520833, 73766.667221),
        (3264282.163292, 32700.854167, 46211.113776),
        (3652807.163292, 26225.4375, 46211.113776),
        (3834665.512458, 19750.020833, 39322.225415),
        (4016523.861625, 13274.604167, 32433.337054),
        (4198382.210792, 6799.1875, 25544.448693),
        (4430407.154979, 323.770833, 18655.560332),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_simple_moo():
    """moo1.949 lines 1166-1186: simple_moo.gms, default GRIDPOINTS=3."""
    moo = _build_simple_moo_model()
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=3),
    )
    expected = [(-7, 9), (-3.5, 3.5), (6, -2)]
    _approx_df(result, ["i1", "i2"], expected)


# moo1.949 lines 1189-1250: moo02_payoff_min_max.gms - exercises moo.gms's
# `min`/`max` override (skip the payoff table, supply ranges directly).
# Not implemented yet.


def test_simple_moo_nlp():
    """moo1.949 lines 1251-1285: simple_moo_nlp.gms, gridpoints=10."""
    moo = _build_simple_moo_nlp_model()
    result = moo.solve(
        method="epsconstraint",
        method_options=Augmecon2Options(gridpoints=10),
    )
    expected = [
        (1e-6, 0.998003),
        (0.003273, 0.888855),
        (0.013947, 0.777748),
        (0.033679, 0.666642),
        (0.064851, 0.555535),
        (0.111119, 0.444428),
        (0.178642, 0.333321),
        (0.279423, 0.222214),
        (0.444453, 0.111107),
        (0.999962, 0.0),
    ]
    _approx_df(result, ["k1", "k2"], expected)


# moo1.949 lines 1288-1324: infeasible model during EpsConstraint with
# fallback_solver, expecting 0 pareto points (+ a parallel_jobs=2 variant).
# Both depend on the `min`/`max` override above.


# ============================================================================
# RandomWeighting - GAMS's RNG and numpy's are different algorithms, but
# most of these models have too few genuinely efficient vertices for that
# to matter: any reasonable sample of weight vectors finds the same ones,
# so most tests below match moo.gms's own reference numbers exactly. Where
# one doesn't (noted individually), the test pins GAMSPy's actual output as
# a regression baseline instead.
# ============================================================================


def test_random_weighting_epscm():
    """moo1.949 lines 1327-1352: epscm.gms, RandomWeighting, iterations=50 -
    exact match."""
    moo = _build_power_model(_EPSCM_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=50),
    )
    expected = [
        (3075000, 62460, 31000),
        (3225000, 55260, 41000),
        (3855000, 45180, 27000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_random_weighting_epscmmip():
    """moo1.949 lines 1353-1383: epscmmip.gms, RandomWeighting,
    iterations=10 - exact match."""
    moo = _build_epscmmip_model()
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=10),
    )
    expected = [
        (2103, 1529),
        (2059, 1694),
        (1893, 1902),
        (1814, 1949),
        (1711, 2002),
        (1636, 2012),
        (1547, 2020),
    ]
    _approx_df(result, ["k1", "k2"], expected)


def test_random_weighting_moo02_2obj():
    """moo1.949 lines 1384-1408: moo02.gms, RandomWeighting, 2 objectives -
    exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=2)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=15),
    )
    expected = [
        (2112000, 85824),
        (3180000, 50580),
        (4380000, 21780),
        (4470000, 20340),
    ]
    _approx_df(result, ["cost", "CO2emission"], expected)


def test_random_weighting_moo02_3obj():
    """moo1.949 lines 1409-1446: moo02.gms, RandomWeighting, 3 objectives -
    exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=15),
    )
    expected = [
        (2112000, 85824, 57600),
        (2304000, 82944, 64000),
        (2406000, 87840, 67400),
        (3120000, 63360, 64000),
        (3630000, 87840, 81000),
        (4380000, 21780, 22000),
        (4470000, 20340, 20000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_random_weighting_zero_obj_2obj():
    """moo1.949 lines 1447-1469: moo02_zero_obj.gms, RandomWeighting,
    NBOBJ=2, CO2=1 - exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=2)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=15),
    )
    expected = [(2112000, 57600), (3180000, 22000), (4170000, 0)]
    _approx_df(result, ["cost", "CO2emission"], expected)


def test_random_weighting_zero_obj_3obj():
    """moo1.949 lines 1470-1507: moo02_zero_obj.gms, RandomWeighting,
    NBOBJ=3, CO2=1 - exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=3)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=15),
    )
    expected = [
        (2112000, 57600, 57600),
        (2304000, 57600, 64000),
        (2406000, 61000, 67400),
        (3120000, 44000, 64000),
        (3180000, 22000, 22000),
        (3630000, 61000, 81000),
        (4470000, 0, 20000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_random_weighting_zero_obj_co2_zero_2obj_filtered():
    """moo1.949 lines 1508-1526: moo02_zero_obj.gms, RandomWeighting,
    NBOBJ=2, CO2=0 - min=max skipped (0 active). Differs from moo.gms, which
    returns a single point: a skipped method returns the payoff table's
    points unfiltered."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=2)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=15),
    )
    _approx_df(result, ["cost", "CO2emission"], [(2112000, 0), (2112000, 0)])


def test_random_weighting_zero_obj_co2_zero_2obj_unfiltered():
    """moo1.949 lines 1527-1547: same as above with filter_efficient=False -
    exact match; full-width columns match moo.gms here (0 active
    objectives)."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=2)
    result = moo.solve(
        method="randomweighting",
        moo_options=MultiObjectiveOptions(filter_efficient=False),
        method_options=RandomWeightingOptions(iterations=15),
    )
    _approx_df(result, ["cost", "CO2emission"], [(2112000, 0), (2112000, 0)])


def test_random_weighting_zero_obj_co2_zero_3obj_filtered():
    """moo1.949 lines 1548-1570: moo02_zero_obj.gms, RandomWeighting,
    NBOBJ=3, CO2=0 - CO2emission alone degenerate (2 active), exact match;
    full-width columns diverge from moo.gms here (2 active, narrows
    there)."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=3)
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=15),
    )
    _approx_df(
        result,
        ["cost", "CO2emission", "endogenous"],
        [(2112000, 0, 57600), (2406000, 0, 67400), (3630000, 0, 81000)],
    )


def test_random_weighting_zero_obj_co2_zero_3obj_unfiltered():
    """moo1.949 lines 1571-1611: same as above with filter_efficient=False -
    regression baseline, not an exact match: moo.gms's reference has 12
    duplicate rows (3+3+6), GAMSPy's RNG produces 18 (5+6+7) here. The set
    of efficient points found is identical; only the raw per-point
    duplicate counts differ, because filter_efficient=False keeps every
    raw iteration result and exactly how many of 15 random weight draws
    land on each vertex is RNG-sensitive. Full-width columns diverge from
    moo.gms here (2 active, narrows there)."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=3)
    result = moo.solve(
        method="randomweighting",
        moo_options=MultiObjectiveOptions(filter_efficient=False),
        method_options=RandomWeightingOptions(iterations=15),
    )
    expected = (
        [(2112000, 0, 57600)] * 5
        + [(2406000, 0, 67400)] * 6
        + [(3630000, 0, 81000)] * 7
    )
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_random_weighting_zero_obj_tolerances():
    """moo1.949 lines 1612-1643: moo02_zero_obj.gms, RandomWeighting,
    NBOBJ=3, equality_rel_tol=0.05 - exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=3)
    result = moo.solve(
        method="randomweighting",
        moo_options=MultiObjectiveOptions(equality_rel_tol=0.05),
        method_options=RandomWeightingOptions(iterations=15),
    )
    expected = [
        (2304000, 57600, 64000),
        (3120000, 44000, 64000),
        (3180000, 22000, 22000),
        (3630000, 61000, 81000),
        (4470000, 0, 20000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_random_weighting_simple_moo():
    """moo1.949 lines 1644-1668: simple_moo.gms, RandomWeighting - exact
    match."""
    moo = _build_simple_moo_model()
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=10),
    )
    expected = [(-7, 9), (-6, 6), (-2, 2), (6, -2)]
    _approx_df(result, ["i1", "i2"], expected)


def test_random_weighting_simple_moo_nlp():
    """moo1.949 lines 1669-1710: simple_moo_nlp.gms, RandomWeighting -
    exact match."""
    moo = _build_simple_moo_nlp_model()
    result = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=10),
    )
    expected = [
        (0.0, 0.999962),
        (0.052077, 0.595668),
        (0.075486, 0.525992),
        (0.104664, 0.457627),
        (0.185198, 0.324505),
        (0.199778, 0.305848),
        (0.38924, 0.141458),
        (0.458692, 0.104156),
        (0.622555, 0.044512),
        (0.763006, 0.016002),
        (0.853967, 0.00576),
        (0.999962, 0.0),
    ]
    _approx_df(result, ["k1", "k2"], expected)


# ============================================================================
# Sandwiching
# ============================================================================


def _build_moo03_model(p_val=2, m_val=3):
    """moo03.gms/"bensolvehedron":
    an instance of the Bensolvehedron benchmark family, parameterized by the
    number of objectives (`p_val`, default 2) and polyhedron complexity
    (`m_val`, default 3)."""
    p2m = p_val + 2 * m_val
    n_val = p2m**p_val
    n2_val = 2 * n_val

    m = Container()
    p = Set(m, "p", records=[f"p{i + 1}" for i in range(p_val)])
    n2 = Set(m, "n2", records=[f"n{i + 1}" for i in range(n2_val)])
    n = Set(m, "n", domain=[n2], records=[f"n{i + 1}" for i in range(n_val)])

    a = Parameter(m, "A", domain=[n2, n])
    b = Parameter(m, "b", domain=[n2])
    c = Parameter(m, "C", domain=[p, n])

    a[n, n] = 1
    a[n2, n].where[Ord(n2) == Ord(n) + n_val] = -1
    b[n] = 1

    c_vals = [i - ((p2m - 1) / 2) - 1 for i in range(1, p2m + 1)]
    combinations = list(itertools.product(c_vals, repeat=p_val))
    c_records = [
        (f"p{p_idx + 1}", f"n{n_idx + 1}", combinations[n_idx][p_idx])
        for n_idx in range(n_val)
        for p_idx in range(p_val)
    ]
    c.setRecords(pd.DataFrame(c_records, columns=["p", "n", "value"]))

    x = Variable(m, "X", domain=[n], type="Positive")
    z = [Variable(m, f"Z_{i + 1}", type="Free") for i in range(p_val)]

    constraints = Equation(m, "constraints", domain=[n2])
    constraints[n2] = Sum(n, a[n2, n] * x[n]) <= b[n2]

    objective_eqs = []
    for i in range(p_val):
        eq = Equation(m, f"obj_eq_{i + 1}")
        eq[...] = z[i] == Sum(n, c[f"p{i + 1}", n] * x[n])
        objective_eqs.append(eq)

    objectives = [Objective(z[i], Sense.MIN, name=f"p{i + 1}") for i in range(p_val)]
    return MultiObjectiveModel(
        container=m,
        equations=objective_eqs + [constraints],
        objectives=objectives,
        problem=Problem.LP,
    )


def test_sandwiching_moo02_2obj():
    """moo1.949 lines 1713-1735: moo02.gms, Sandwiching - exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=2)
    result = moo.solve(method="sandwiching")
    expected = [(2112000, 85824), (3180000, 50580), (4470000, 20340)]
    _approx_df(result, ["cost", "CO2emission"], expected)


def test_sandwiching_moo02_3obj():
    """moo1.949 lines 1736-1773: moo02.gms, Sandwiching, NBOBJ=3 - exact
    match."""
    moo = _build_power_model(_MOO02_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(method="sandwiching")
    expected = [
        (2112000, 85824, 57600),
        (2304000, 82944, 64000),
        (2406000, 87840, 67400),
        (3120000, 63360, 64000),
        (3180000, 50580, 22000),
        (3630000, 87840, 81000),
        (4470000, 20340, 20000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_sandwiching_moo03_2obj():
    """moo1.949 lines 1774-1814: moo03.gms/bensolvehedron, Sandwiching. Same
    number of points as moo.gms, but two are other vertices of the Pareto
    front: (-62, -12)/(-12, -62) instead of moo.gms's (-63, -7)/(-7, -63).
    Both are efficient and both are optimal for the weights (5, 1)
    (5*p1 + p2 = -322). The model is symmetric, so the first weights (1, 1)
    already have two optimal vertices, mirror images of each other; which one
    the solver returns decides the rest of the run."""
    moo = _build_moo03_model()
    result = moo.solve(method="sandwiching")
    expected = [
        (-64, 0),
        (-62, -12),
        (-61, -15),
        (-58, -22),
        (-55, -27),
        (-50, -34),
        (-34, -50),
        (-27, -55),
        (-22, -58),
        (-15, -61),
        (-12, -62),
        (0, -64),
    ]
    _approx_df(result, ["p1", "p2"], expected)


def test_sandwiching_epscm():
    """moo1.949 lines 1815-1840: epscm.gms, method=Sandwiching ("pareto
    points lie on edge of IPS face") - exact match."""
    moo = _build_power_model(_EPSCM_CAPACITY, _MOO02_CO2, nb_obj=3)
    result = moo.solve(method="sandwiching")
    expected = [
        (3075000, 62460, 31000),
        (3225000, 55260, 41000),
        (3855000, 45180, 27000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_sandwiching_zero_obj_2obj():
    """moo1.949 lines 1841-1863: moo02_zero_obj.gms, Sandwiching, NBOBJ=2,
    CO2=1 - exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=2)
    result = moo.solve(method="sandwiching")
    expected = [(2112000, 57600), (3180000, 22000), (4170000, 0)]
    _approx_df(result, ["cost", "CO2emission"], expected)


@pytest.mark.skipif(
    platform.system() == "Darwin" and platform.machine() == "x86_64",
    reason="Sandwiching is shaky on x86 MAC machines.",
)
def test_sandwiching_zero_obj_3obj():
    """moo1.949 lines 1864-1904: moo02_zero_obj.gms, Sandwiching, NBOBJ=3,
    CO2=1 - exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=3)
    result = moo.solve(method="sandwiching")
    expected = [
        (2112000, 57600, 57600),
        (2304000, 57600, 64000),
        (2406000, 61000, 67400),
        (3120000, 44000, 64000),
        (3180000, 22000, 22000),
        (3630000, 61000, 81000),
        (4470000, 0, 20000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_sandwiching_zero_obj_co2_zero_2obj():
    """moo1.949 lines 1905-1923: CO2=0, NBOBJ=2 - both objectives degenerate
    (0 active). Differs from moo.gms, which returns a single point: a
    skipped method returns the payoff table's points unfiltered."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=2)
    result = moo.solve(method="sandwiching")
    _approx_df(result, ["cost", "CO2emission"], [(2112000, 0), (2112000, 0)])


def test_sandwiching_zero_obj_co2_zero_3obj():
    """moo1.949 lines 1924-1946: CO2=0, NBOBJ=3 - CO2emission alone
    degenerate (2 active), exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(0.0), nb_obj=3)
    result = moo.solve(method="sandwiching")
    expected = [(2112000, 0, 57600), (2406000, 0, 67400), (3630000, 0, 81000)]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_sandwiching_zero_obj_tolerances():
    """moo1.949 lines 1947-1984: moo02_zero_obj.gms, Sandwiching, NBOBJ=3,
    equality_rel_tol=0.05 - exact match."""
    moo = _build_power_model(_MOO02_CAPACITY, _zero_obj_co2(1.0), nb_obj=3)
    result = moo.solve(
        method="sandwiching",
        moo_options=MultiObjectiveOptions(equality_rel_tol=0.05),
    )
    expected = [
        (2112000, 57600, 57600),
        (2304000, 57600, 64000),
        (2406000, 61000, 67400),
        (3120000, 44000, 64000),
        (3180000, 22000, 22000),
        (3630000, 61000, 81000),
        (4470000, 0, 20000),
    ]
    _approx_df(result, ["cost", "CO2emission", "endogenous"], expected)


def test_sandwiching_simple_moo():
    """moo1.949 lines 1985-2006: simple_moo.gms, Sandwiching - exact match."""
    moo = _build_simple_moo_model()
    result = moo.solve(method="sandwiching")
    expected = [(-7, 9), (-6, 6), (-2, 2), (6, -2)]
    _approx_df(result, ["i1", "i2"], expected)
