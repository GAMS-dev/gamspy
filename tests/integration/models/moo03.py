import itertools

import pandas as pd

from gamspy import (
    Container,
    Equation,
    MultiObjectiveModel,
    Objective,
    Ord,
    Parameter,
    Problem,
    Sense,
    Set,
    Sum,
    Variable,
)


def build_and_solve_bensolvehedron(p_val=3, m_val=3):
    # Calculated dimensions
    p2m = p_val + 2 * m_val
    n_val = p2m**p_val
    n2_val = 2 * n_val

    container = Container()
    p = Set(
        container,
        "p",
        records=[f"p{i + 1}" for i in range(p_val)],
        description="objectives",
    )
    n2 = Set(
        container,
        "n2",
        records=[f"n{i + 1}" for i in range(n2_val)],
        description="variables 2x",
    )

    n = Set(
        container,
        "n",
        domain=[n2],
        records=[f"n{i + 1}" for i in range(n_val)],
        description="variables",
    )

    A = Parameter(container, "A", domain=[n2, n], description="constraint matrix")
    b = Parameter(container, "b", domain=[n2], description="constraint vector")
    C = Parameter(container, "C", domain=[p, n], description="objective matrix")

    A[n, n] = 1
    A[n2, n].where[Ord(n2) == Ord(n) + n_val] = -1
    b[n] = 1

    c_vals = [i - ((p2m - 1) / 2) - 1 for i in range(1, p2m + 1)]
    combinations = list(itertools.product(c_vals, repeat=p_val))
    C_records = []
    for n_idx in range(n_val):
        for p_idx in range(p_val):
            C_records.append(
                (f"p{p_idx + 1}", f"n{n_idx + 1}", combinations[n_idx][p_idx])
            )
    C.setRecords(pd.DataFrame(C_records, columns=["p", "n", "value"]))

    X = Variable(
        container, "X", domain=[n], type="Positive", description="decision variables"
    )
    Z = [
        Variable(container, f"Z_{i + 1}", type="Free", description=f"Objective {i + 1}")
        for i in range(p_val)
    ]

    constraints = Equation(container, "constraints", domain=[n2])
    constraints[n2] = Sum(n, A[n2, n] * X[n]) <= b[n2]

    objective_eqs = []
    for i in range(p_val):
        eq = Equation(container, f"obj_eq_{i + 1}")
        eq[...] = Z[i] == Sum(n, C[f"p{i + 1}", n] * X[n])
        objective_eqs.append(eq)

    objectives = [Objective(Z[i], Sense.MIN, name=f"p{i + 1}") for i in range(p_val)]

    moo = MultiObjectiveModel(
        container=container,
        name="bensolvehedron",
        equations=objective_eqs + [constraints],
        objectives=objectives,
        problem=Problem.LP,
    )

    pareto_front = moo.solve(method="sandwiching")

    return pareto_front


def main():
    results = build_and_solve_bensolvehedron()
    print("Pareto Front Results:")
    print(results.pareto_points)

    import numpy as np

    points = results.pareto_points
    assert len(points) == 165
    assert np.allclose(points.min(), [-810, -810, -810])
    assert np.allclose(points.max(), [-10, -10, -10])


if __name__ == "__main__":
    main()
