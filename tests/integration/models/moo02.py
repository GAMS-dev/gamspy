from gamspy import (
    Augmecon2Options,
    Container,
    Equation,
    MultiObjectiveModel,
    Objective,
    Parameter,
    Problem,
    Sense,
    Set,
    Sum,
    Variable,
)


def build_and_solve_power_generation(nb_obj: int = 2):
    m = Container()

    p = Set(
        m,
        "p",
        records=["Lignite", "Oil", "Gas", "RES"],
        description="power generation units",
    )
    i = Set(m, "i", records=["base", "middle", "peak"], description="load areas")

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
    pi = Set(
        m,
        "pi",
        domain=[p, i],
        records=pi_records,
        description="availability of unit for load types",
    )

    es = Set(
        m,
        "es",
        domain=[p],
        records=["Lignite", "RES"],
        description="endogenous sources",
    )

    pheader = Set(m, "pheader", records=["capacity", "cost", "CO2emission"])
    pdata = Parameter(
        m,
        name="pdata",
        domain=[pheader, p],
        records=[
            ("capacity", "Lignite", 61000.0),
            ("capacity", "Oil", 25000.0),
            ("capacity", "Gas", 42000.0),
            ("capacity", "RES", 20000.0),
            ("cost", "Lignite", 30.0),
            ("cost", "Oil", 75.0),
            ("cost", "Gas", 60.0),
            ("cost", "RES", 90.0),
            ("CO2emission", "Lignite", 1.44),
            ("CO2emission", "Oil", 0.72),
            ("CO2emission", "Gas", 0.45),
            ("CO2emission", "RES", 0.0),
        ],
    )

    # Annual demand & load fractions
    ad = 64000
    df = Parameter(
        m, "df", domain=[i], records=[("base", 0.6), ("middle", 0.3), ("peak", 0.1)]
    )
    demand = Parameter(
        m, "demand", domain=[i], description="demand for load type in GWh"
    )
    demand[i] = ad * df[i]

    COST = Variable(m, "cost", type="Free")
    CO2 = Variable(m, "CO2emissions", type="Free")
    ES = Variable(m, "endogenous", type="Free")

    X = Variable(m, "X", type="Positive", domain=[p, i], description="production level")

    objcost = Equation(m, "objcost", description="objective for minimizing cost in K$")
    objcost[...] = Sum(pi[p, i], pdata["cost", p] * X[p, i]) == COST

    objco2 = Equation(
        m, "objco2", description="objective for minimizing CO2 emissions in Kt"
    )
    objco2[...] = Sum(pi[p, i], pdata["CO2emission", p] * X[p, i]) == CO2

    objes = Equation(
        m, "objes", description="objective for maximizing endogenous sources in GWh"
    )
    objes[...] = Sum(pi[p, i].where[es[p]], X[p, i]) == ES

    defcap = Equation(m, "defcap", domain=[p], description="capacity constraint")
    defcap[p] = Sum(pi[p, i], X[p, i]) <= pdata["capacity", p]

    defdem = Equation(m, "defdem", domain=[i], description="demand satisfaction")
    defdem[i] = Sum(pi[p, i], X[p, i]) >= demand[i]

    objectives = [
        Objective(COST, Sense.MIN, name="cost"),
        Objective(CO2, Sense.MIN, name="CO2emission"),
    ]

    if nb_obj == 3:
        objectives.append(Objective(ES, Sense.MAX, name="endogenous"))

    moo = MultiObjectiveModel(
        container=m,
        name="example",
        equations=m.getEquations(),
        objectives=objectives,
        problem=Problem.LP,
    )

    pareto_front = moo.solve(
        method="augmecon2",
        method_options=Augmecon2Options(gridpoints=10),
    )

    return pareto_front


def main():
    # Test with 2 objectives
    print("--- Solving with 2 Objectives ---")
    results_2 = build_and_solve_power_generation(nb_obj=2)
    print(results_2.pareto_points)

    # Test with 3 objectives
    print("\n--- Solving with 3 Objectives ---")
    results_3 = build_and_solve_power_generation(nb_obj=3)
    print(results_3.pareto_points)

    import numpy as np

    expected_2 = [
        [2112000.0, 85824],
        [2332484.848485, 78548],
        [2552969.69697, 71272],
        [2773454.545455, 63996],
        [2993939.393939, 56720],
        [3227333.333333, 49444],
        [3530500.0, 42168],
        [3833666.666667, 34892],
        [4136833.333333, 27616],
        [4470000.0, 20340],
    ]
    assert len(results_2.pareto_points) == len(expected_2)
    assert np.allclose(results_2.pareto_points.to_numpy(), expected_2, rtol=1e-3)

    points_3 = results_3.pareto_points
    assert len(points_3) == 40
    assert np.allclose(points_3.min(), [2112000, 20340, 20000], rtol=1e-3)
    assert np.allclose(points_3.max(), [4470000, 87840, 81000], rtol=1e-3)


if __name__ == "__main__":
    main()
