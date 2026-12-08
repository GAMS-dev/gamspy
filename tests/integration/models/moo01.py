import numpy as np

import gamspy.math as math
from gamspy import (
    Container,
    Equation,
    MultiObjectiveModel,
    Objective,
    Parameter,
    Problem,
    RandomWeightingOptions,
    Sense,
    Set,
    Sum,
    Variable,
)


def build_and_solve_knapsack(nb_itm=50, nb_dim=2, nb_obj=2):
    np.random.seed(42)

    m = Container()

    i = Set(
        m, "i", records=[f"i{x}" for x in range(1, nb_itm + 1)], description="items"
    )
    j = Set(
        m,
        "j",
        records=[f"j{x}" for x in range(1, nb_dim + 1)],
        description="weight dimensions",
    )
    k = Set(
        m,
        "k",
        records=[f"k{x}" for x in range(1, nb_obj + 1)],
        description="value dimensions",
    )

    a = Parameter(m, "a", domain=[i, j], description="weights of item i")
    c = Parameter(m, "c", domain=[i, k], description="values of item i")
    b = Parameter(m, "b", domain=[j], description="knapsack capacity")

    a[...] = math.uniformInt(1, 100)
    c[...] = math.uniformInt(1, 100)
    b[...] = math.uniformInt(1, 100) * (nb_itm / 4)

    X = Variable(m, "X", domain=[i], type="Binary", description="decision variables")

    con = Equation(m, "con", domain=[j], description="capacity constraints")
    con[j] = Sum(i, a[i, j] * X[i]) <= b[j]

    objectives = [
        Objective(Sum(i, c[i, kk] * X[i]), Sense.MAX, name=f"Obj_{kk}")
        for kk in k.toList()
    ]

    moo = MultiObjectiveModel(
        container=m,
        name="knapsack_moo",
        equations=[con],
        objectives=objectives,
        problem=Problem.MIP,
    )

    pareto_front = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=20),
    )

    return pareto_front


def main():
    results = build_and_solve_knapsack(nb_itm=50, nb_dim=2, nb_obj=2)
    print("Pareto Front Results:")
    print(results.pareto_points)

    expected = [
        [1137, 783],
        [1130, 827],
        [1121, 876],
        [1105, 932],
        [1063, 990],
        [1030, 1024],
        [953, 1076],
    ]
    assert len(results.pareto_points) == len(expected)
    assert np.allclose(results.pareto_points.to_numpy(), expected, rtol=1e-3)


if __name__ == "__main__":
    main()
