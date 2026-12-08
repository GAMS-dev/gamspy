from gamspy import (
    Container,
    Equation,
    MultiObjectiveModel,
    Objective,
    Problem,
    RandomWeightingOptions,
    Sense,
    Variable,
)


def main():
    m = Container()
    x = Variable(m, "x", type="Positive")
    y = Variable(m, "y", type="Positive")

    Equation(m, "eq", definition=x + y <= 10)

    moo = MultiObjectiveModel(
        container=m,
        equations=m.getEquations(),
        objectives=[
            Objective(x, Sense.MAX, name="x"),
            Objective(y, Sense.MAX, name="y"),
        ],
        problem=Problem.LP,
    )

    pareto_front = moo.solve(
        method="randomweighting",
        method_options=RandomWeightingOptions(iterations=20),
    )

    return pareto_front


if __name__ == "__main__":
    results = main()
    print("Pareto Front Results:")
    print(results.pareto_points)

    import numpy as np

    assert len(results.pareto_points) == 2
    assert np.allclose(results.pareto_points.to_numpy(), [[10, 0], [0, 10]])
