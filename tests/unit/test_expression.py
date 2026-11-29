import math

import numpy as np
import pytest

import gamspy as gp
from gamspy._algebra.expression import find_symbols, find_symbols_in_conditions
from gamspy.exceptions import ValidationError

pytestmark = pytest.mark.unit


def test_expression_evaluation():
    m = gp.Container()
    i = gp.Set(m, "i", records=["i1", "i2"])
    j = gp.Set(m, "j", records=["j1", "j2"])
    a = gp.Parameter(
        m,
        "a",
        domain=[i, j],
        records=[
            ["i1", "j1", 5],
            ["i1", "j2", 10],
            ["i2", "j1", 15],
            ["i2", "j2", 20],
        ],
    )
    b = gp.Parameter(
        m,
        "b",
        domain=[i, j],
        records=[
            ["i1", "j1", 2],
            ["i1", "j2", 4],
            ["i2", "j1", 6],
            ["i2", "j2", 8],
        ],
    )

    c = gp.Parameter(m, "c", domain=[i, j])

    # expression.records

    # full domain
    c[...] = a + b
    assert c.records.equals((a + b).records)
    assert (a + b).toList() == [
        ["i1", "j1", 7.0],
        ["i1", "j2", 14.0],
        ["i2", "j1", 21.0],
        ["i2", "j2", 28.0],
    ]

    # Indices are set + literal
    c[...] = a[i, "j1"] + b["i1", j]
    assert c.records.equals((a[i, "j1"] + b["i1", j]).records)

    # Indices are all literals
    assert (a["i1", "j1"] + b["i1", "j1"]).records.values.tolist()[0][0] == 7.0

    # Calculation with dimension = 0
    d = gp.Parameter(m, "d", records=5)
    e = gp.Parameter(m, "e", records=6)
    assert (d + e).records.values.tolist()[0][0] == 11
    assert (d + e).toValue() == 11
    assert ((d + e) * 5).toValue() == 55

    # operation.records
    c[...] = a + b
    e[...] = gp.Sum((i, j), c[i, j])
    assert e.records.equals(gp.Sum((i, j), c[i, j]).records)
    assert gp.Sum(j, c[i, j]).toList() == [["i1", 21.0], ["i2", 49.0]]
    e[...] = gp.Sum(i, gp.Sum(j, c[i, j]))
    assert e.records.equals(gp.Sum(i, gp.Sum(j, c[i, j])).records)

    # mathop.records
    f = gp.Parameter(m, "f", records=5)
    assert math.isclose(gp.math.exp(f).records.values.item(), 148.4131591025766)
    assert math.isclose(gp.math.sin(90).records.values.item(), 0.8939966636005579)
    assert math.isclose(gp.math.sin(90).toValue(), 0.8939966636005579)

    k = gp.Set(m, name="k", records=["k1", "k2", "k3"])
    g = gp.Parameter(m, "g", domain=k, records=[("k1", 4), ("k2", 10), ("k3", 0.5)])
    assert gp.math.lse_max(g[k], 5).records.values.tolist() == [
        ["k1", 5.313261687518223],
        ["k2", 10.006715348489118],
        ["k3", 5.011047744848594],
    ]
    assert gp.math.lse_max(g[k], 5).toList() == [
        ["k1", 5.313261687518223],
        ["k2", 10.006715348489118],
        ["k3", 5.011047744848594],
    ]

    # condition.records
    c[...] = a.where[a > 2]
    assert c.records.equals(a.where[a > 2].records)

    seed = 123
    m = gp.Container()
    A = gp.Set(m, records=range(2))
    S = gp.Set(m, records=range(2))
    AS = gp.Set(m, domain=[A, S])
    AS.generateRecords(seed=seed)
    risk_weight = gp.Parameter(m, domain=[A, S])
    risk_weight.generateRecords(seed=seed)
    exposure = gp.Parameter(m, domain=[A, S])
    segment_vars = gp.Parameter(m, domain=[A, S])
    risk_weight.generateRecords(seed=seed)
    exposure.generateRecords(seed=seed)
    segment_vars.generateRecords(seed=seed)
    assert np.isclose(
        gp.Sum(AS[A, S], risk_weight[AS] * exposure[AS] * segment_vars[AS])
        .records["value"]
        .to_numpy(),
        np.array([3.17705801e-01, 1.55903456e-04, 1.07003390e-02, 6.26734443e-03]),
    ).all()


def test_assume_variable_suffix(transport, set_options):
    m, canning_plants, markets, distances, capacities, demands = transport

    i = gp.Set(m, name="i", records=canning_plants)
    j = gp.Set(m, name="j", records=markets)

    a = gp.Parameter(m, name="a", domain=i, records=capacities)
    b = gp.Parameter(m, name="b", domain=j, records=demands)
    d = gp.Parameter(m, name="d", domain=[i, j], records=distances)
    c = gp.Parameter(
        m,
        name="c",
        domain=[i, j],
        description="transport cost in thousands of dollars per case",
    )
    c[i, j] = 90 * d[i, j] / 1000

    # Variable
    x = gp.Variable(
        m,
        name="x",
        domain=[i, j],
        type="Positive",
        description="shipment quantities in cases",
    )

    # Equation
    supply = gp.Equation(
        m,
        name="supply",
        domain=i,
        description="observe supply limit at plant i",
    )
    demand = gp.Equation(
        m, name="demand", domain=j, description="satisfy demand at market j"
    )

    supply[i] = gp.Sum(j, x[i, j]) <= a[i]
    demand[j] = gp.Sum(i, x[i, j]) >= b[j]
    obj = gp.Sum((i, j), c[i, j] * x[i, j])

    transport = gp.Model(
        m,
        name="transport",
        equations=m.getEquations(),
        problem="LP",
        sense=gp.Sense.MIN,
        objective=obj,
    )
    transport.solve()

    assert obj.toValue() == 153.675
    assert obj.records.values.tolist()[0][0] == 153.675

    set_options({"ASSUME_VARIABLE_SUFFIX": 2})
    assert obj.records.values.tolist()[0][0] == 1.053


def test_empty_indices():
    m = gp.Container()

    i = gp.Set(m, "i", records=["x", "y", "z"])
    a = gp.Parameter(m, "a", domain=i, records=[("x", 1), ("y", 2), ("z", 3)])
    a.where[a > 2] = a * 3
    assert a.records["value"].values.tolist() == [1, 2, 9]
    assert a.getAssignment() == "a(i) $ (a(i) > 2) = a(i) * 3;"

    v = gp.Variable(m, "v", domain=i)
    v.l = 5
    assert v.records["level"].values.tolist() == [5, 5, 5]

    e = gp.Equation(m, "e", domain=i)
    e.m = 5
    assert e.records["marginal"].values.tolist() == [5, 5, 5]

    e[i].where[gp.Ord(i) > 1] = v <= 5
    assert e.getDefinition() == "e(i) $ (ord(i) > 1) .. v(i) =l= 5;"


def test_not_operator_paranthesis():
    m = gp.Container()
    _ = gp.Set(m, "i")
    a = gp.Parameter(m, "a")
    b = gp.Parameter(m, "b")
    c = gp.Parameter(m, "c")
    c[...] = a * ~b
    assert c.getAssignment() == "c = a * (not b);"


def test_expression_order():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)
    v = gp.Variable(m, "v", domain=i)
    e = gp.Equation(m, "e", domain=i)
    e[...] = v[i].where[gp.Ord(i) > 3] == a[i]
    assert e.getDefinition() == "e(i) .. v(i) $ (ord(i) > 3) =e= a(i);"


def _edge_count(graph) -> int:
    return sum(1 for line in graph.body if "->" in line)


def _node_count(graph) -> int:
    return sum(1 for line in graph.body if "->" not in line)


def test_to_graph_expression():
    graphviz = pytest.importorskip("graphviz")
    m = gp.Container()
    a = gp.Parameter(m, "a")
    b = gp.Parameter(m, "b")
    c = gp.Parameter(m, "c")
    d = gp.Parameter(m, "d")

    graph = (a * b + c / d).toGraph()
    assert isinstance(graph, graphviz.Digraph)

    source = graph.source
    for label in ("+", "*", "/", "label=a", "label=b", "label=c", "label=d"):
        assert label in source

    # 7 nodes (+, *, /, a, b, c, d) and 6 edges connecting them.
    assert _node_count(graph) == 7
    assert _edge_count(graph) == 6


def test_to_graph_aggregation():
    pytest.importorskip("graphviz")
    m = gp.Container()
    i = gp.Set(m, "i")
    j = gp.Set(m, "j")
    x = gp.Variable(m, "x", domain=[i, j], type="Positive")
    a = gp.Parameter(m, "a", domain=i)

    graph = (gp.Sum(j, x[i, j]) <= a[i]).toGraph()
    source = graph.source
    assert "label=sum" in source
    assert "=l=" in source
    # The index of the Sum is drawn with an "index"-labeled edge.
    assert "label=index" in source


def test_to_graph_operation_root():
    pytest.importorskip("graphviz")
    m = gp.Container()
    i = gp.Set(m, "i")
    j = gp.Set(m, "j")
    x = gp.Variable(m, "x", domain=[i, j], type="Positive")
    c = gp.Parameter(m, "c", domain=[i, j])

    graph = gp.Sum((i, j), c[i, j] * x[i, j]).toGraph()
    source = graph.source
    assert "label=sum" in source
    # Two index edges (i and j) plus one edge to the body.
    assert source.count("label=index") == 2


def test_to_graph_equation_definition():
    pytest.importorskip("graphviz")
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)
    v = gp.Variable(m, "v", domain=i)
    e = gp.Equation(m, "e", domain=i)
    e[i] = a[i] <= v[i]

    graph = e.toGraph()
    source = graph.source
    assert ".." in source
    assert "=l=" in source


def test_to_graph_parameter_assignment():
    pytest.importorskip("graphviz")
    m = gp.Container()
    i = gp.Set(m, "i")
    j = gp.Set(m, "j")
    d = gp.Parameter(m, "d", domain=[i, j])
    c = gp.Parameter(m, "c", domain=[i, j])
    c[i, j] = 90 * d[i, j] / 1000

    graph = c.toGraph()
    source = graph.source
    assert 'label="="' in source
    assert "label=90" in source
    assert "label=1000" in source


def test_to_graph_condition():
    pytest.importorskip("graphviz")
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)
    v = gp.Variable(m, "v", domain=i)
    e = gp.Equation(m, "e", domain=i)
    e[i] = v[i].where[gp.Ord(i) > 3] == a[i]

    source = e.toGraph().source
    assert 'label="$"' in source
    assert "label=ord" in source


def test_to_graph_unassigned_raises():
    pytest.importorskip("graphviz")
    m = gp.Container()
    a = gp.Parameter(m, "a")
    with pytest.raises(ValidationError):
        a.toGraph()


def test_to_graph_missing_graphviz(monkeypatch):
    import builtins

    m = gp.Container()
    a = gp.Parameter(m, "a")
    b = gp.Parameter(m, "b")

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "graphviz":
            raise ModuleNotFoundError("No module named 'graphviz'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ValidationError, match="graphviz is required"):
        (a + b).toGraph()


def test_latex_unary_operators():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)

    assert (-a[i]).latexRepr() == "-a_{i}"
    assert (-a[i]).gamsRepr() == "(-a(i))"

    assert (~(a[i] > 1)).latexRepr() == r"\neg (a_{i} > 1)"
    assert (~(a[i] > 1)).gamsRepr() == "(not (a(i) > 1))"

    # A negated operand keeps its parentheses wherever a binary minus would
    assert (-a[i] + 1).latexRepr() == "-a_{i} + 1"
    assert (1 - (-a[i])).latexRepr() == "1 - (-a_{i})"
    assert (a[i] * -a[i]).latexRepr() == r"a_{i} \cdot (-a_{i})"
    assert (a[i] * -1).latexRepr() == r"a_{i} \cdot (-1)"
    assert (a[i] + -1).latexRepr() == "a_{i} + (-1)"
    assert (-(-a[i])).latexRepr() == "-(-a_{i})"  # noqa: B002
    assert (-(a[i] + 1)).latexRepr() == "-(a_{i} + 1)"


def test_latex_operators():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)
    b = gp.Parameter(m, "b", domain=i)

    assert (a[i] == b[i]).latexRepr() == "a_{i} = b_{i}"
    assert (a[i] != b[i]).latexRepr() == r"a_{i} \neq b_{i}"
    assert (gp.Card(i) >= 2).latexRepr() == r"\operatorname{card}(i) \geq 2"
    assert (gp.Card(i) <= 2).latexRepr() == r"\operatorname{card}(i) \leq 2"

    # The fraction bar groups its operands, so they need no parentheses
    assert ((a[i] + 1) / (b[i] - 1)).latexRepr() == r"\frac{a_{i} + 1}{b_{i} - 1}"
    assert (a[i] * (a[i] / b[i])).latexRepr() == r"a_{i} \cdot \frac{a_{i}}{b_{i}}"
    assert (a[i] / (a[i] / b[i])).latexRepr() == r"\frac{a_{i}}{\frac{a_{i}}{b_{i}}}"


def test_latex_numbers():
    m = gp.Container()
    a = gp.Parameter(m, "a")

    assert (a * 1.5e-7).latexRepr() == r"a \cdot (1.5 \cdot 10^{-7})"
    assert (1.5e-7 * a).latexRepr() == r"1.5 \cdot 10^{-7} \cdot a"
    assert (a * 1e20).latexRepr() == r"a \cdot 10^{20}"
    assert (a + gp.SpecialValues.POSINF).latexRepr() == r"a + \infty"
    assert (a + gp.SpecialValues.NEGINF).latexRepr() == r"a + (-\infty)"
    assert (a + gp.SpecialValues.EPS).latexRepr() == r"a + \text{EPS}"
    assert (a + gp.SpecialValues.NA).latexRepr() == r"a + \text{NA}"
    assert gp.Number(-2).latexRepr() == "-2"


def test_latex_operations():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)
    b = gp.Parameter(m, "b", domain=i)
    p = gp.Parameter(m, "p")

    # The body of a big operator is parenthesized if it contains + or -
    assert gp.Sum(i, a[i] + b[i]).latexRepr() == r"\sum_{i} (a_{i} + b_{i})"
    assert gp.Sum(i, a[i] * b[i]).latexRepr() == r"\sum_{i} a_{i} \cdot b_{i}"
    assert (p * gp.Sum(i, a[i] + b[i])).latexRepr() == (
        r"p \cdot \sum_{i} (a_{i} + b_{i})"
    )

    # The scope of a big operator extends to the right
    assert (gp.Sum(i, a[i]) * p).latexRepr() == r"(\sum_{i} a_{i}) \cdot p"
    assert (gp.Sum(i, a[i]) + p).latexRepr() == r"\sum_{i} a_{i} + p"
    assert (p * gp.Sum(i, a[i]) * p).latexRepr() == (
        r"(p \cdot \sum_{i} a_{i}) \cdot p"
    )

    assert gp.Product(i, a[i]).latexRepr() == r"\prod_{i} a_{i}"
    assert gp.Smax(i, a[i]).latexRepr() == r"\max_{i} a_{i}"
    assert gp.Smin(i, a[i]).latexRepr() == r"\min_{i} a_{i}"
    assert gp.Sand(i, a[i] > 0).latexRepr() == r"\bigwedge_{i} (a_{i} > 0)"
    assert gp.Sor(i, a[i] > 0).latexRepr() == r"\bigvee_{i} (a_{i} > 0)"

    # A condition applies to its whole operand
    assert (a[i] + 1).where[b[i] > 0].latexRepr() == r"(a_{i} + 1) ~ | ~ b_{i} > 0"
    assert gp.Sum(i, a[i].where[b[i]]).latexRepr() == r"\sum_{i} (a_{i} ~ | ~ b_{i})"

    # The conditions of all indices are kept
    j = gp.Set(m, "j")
    c = gp.Parameter(m, "c", domain=j)
    x = gp.Variable(m, "x", domain=[i, j])
    assert gp.Sum((i.where[a[i] > 0], j.where[c[j] > 0]), x[i, j]).latexRepr() == (
        r"\sum_{i,j ~ | ~ a_{i} > 0 \wedge c_{j} > 0} x_{i,j}"
    )
    assert gp.Sum(
        (i.where[(a[i] > 0) | (b[i] > 0)], j.where[c[j] > 0]), x[i, j]
    ).latexRepr() == (
        r"\sum_{i,j ~ | ~ (a_{i} > 0 \vee b_{i} > 0) \wedge c_{j} > 0} x_{i,j}"
    )
    assert gp.Sum(i.where[(a[i] > 0) | (b[i] > 0)], a[i]).latexRepr() == (
        r"\sum_{i ~ | ~ a_{i} > 0 \vee b_{i} > 0} a_{i}"
    )


def test_latex_math_functions():
    m = gp.Container()
    i = gp.Set(m, "i", records=["i_1"])
    a = gp.Parameter(m, "a", domain=i)
    x = gp.Variable(m, "x", domain=i)

    assert (x[i] ** 2).latexRepr() == "x_{i}^{2}"
    assert ((x[i] + 1) ** 2).latexRepr() == "(x_{i} + 1)^{2}"
    assert ((-x[i]) ** 2).latexRepr() == "(-x_{i})^{2}"
    assert ((x[i] ** 2) ** 3).latexRepr() == "(x_{i}^{2})^{3}"
    assert (x[i] ** a[i]).latexRepr() == "x_{i}^{a_{i}}"
    assert (2 ** x[i]).latexRepr() == "2^{x_{i}}"
    assert gp.math.sqr(x[i] - 1).latexRepr() == "(x_{i} - 1)^{2}"
    assert (x.l[i] ** 2).latexRepr() == r"({x}^{\mathrm{l}}_{i})^{2}"
    assert gp.math.sqrt(x[i] + 1).latexRepr() == r"\sqrt{x_{i} + 1}"
    assert gp.math.abs(x[i]).latexRepr() == r"\lvert x_{i} \rvert"
    assert gp.math.floor(a[i]).latexRepr() == r"\lfloor a_{i} \rfloor"
    assert gp.math.ceil(a[i]).latexRepr() == r"\lceil a_{i} \rceil"
    assert gp.math.exp(x[i]).latexRepr() == r"\exp(x_{i})"
    assert gp.math.log(x[i]).latexRepr() == r"\ln(x_{i})"
    assert gp.math.log10(x[i]).latexRepr() == r"\log_{10}(x_{i})"
    assert gp.math.Max(x[i], a[i]).latexRepr() == r"\max(x_{i},a_{i})"
    assert (a[i] % 3).latexRepr() == r"\operatorname{mod}(a_{i},3)"
    assert gp.math.same_as(i, "i_1").latexRepr() == (
        r"\operatorname{sameAs}(i,\text{`i\_1'})"
    )


def test_unicode_unary_operators():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)

    assert (-a[i]).unicodeRepr() == "-a[i]"
    assert (~(a[i] > 1)).unicodeRepr() == "¬(a[i] > 1)"

    # A negated operand keeps its parentheses wherever a binary minus would
    assert (-a[i] + 1).unicodeRepr() == "-a[i] + 1"
    assert (1 - (-a[i])).unicodeRepr() == "1 - (-a[i])"
    assert (a[i] * -a[i]).unicodeRepr() == "a[i] · (-a[i])"
    assert (a[i] * -1).unicodeRepr() == "a[i] · (-1)"
    assert (-(-a[i])).unicodeRepr() == "-(-a[i])"  # noqa: B002
    assert (-(a[i] + 1)).unicodeRepr() == "-(a[i] + 1)"


def test_unicode_operators():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)
    b = gp.Parameter(m, "b", domain=i)
    p = gp.Parameter(m, "p")

    assert (a[i] == b[i]).unicodeRepr() == "a[i] = b[i]"
    assert (a[i] != b[i]).unicodeRepr() == "a[i] ≠ b[i]"
    assert (gp.Card(i) >= 2).unicodeRepr() == "card(i) ≥ 2"
    assert (gp.Ord(i) <= 2).unicodeRepr() == "ord(i) ≤ 2"
    assert ((a[i] > 0) | (b[i] > 0)).unicodeRepr() == "a[i] > 0 ∨ b[i] > 0"  # noqa: RUF001
    assert ((a[i] > 0) & (b[i] > 0)).unicodeRepr() == "a[i] > 0 ∧ b[i] > 0"

    # Without a fraction bar, a division is parenthesized like any other operator
    assert ((a[i] + 1) / (b[i] - 1)).unicodeRepr() == "(a[i] + 1) / (b[i] - 1)"
    assert (a[i] * (a[i] / b[i])).unicodeRepr() == "a[i] · (a[i] / b[i])"
    assert (a[i] / (a[i] / b[i])).unicodeRepr() == "a[i] / (a[i] / b[i])"
    assert (a[i] / b[i] * p).unicodeRepr() == "a[i] / b[i] · p"
    assert (gp.Sum(i, a[i]) / p).unicodeRepr() == "(∑(i) a[i]) / p"


def test_unicode_numbers():
    m = gp.Container()
    a = gp.Parameter(m, "a")

    assert (a * 1.5e-7).unicodeRepr() == "a · (1.5 · 10⁻⁷)"
    assert (1.5e-7 * a).unicodeRepr() == "1.5 · 10⁻⁷ · a"
    assert (a * 1e20).unicodeRepr() == "a · 10²⁰"
    assert (a + gp.SpecialValues.POSINF).unicodeRepr() == "a + ∞"
    assert (a + gp.SpecialValues.NEGINF).unicodeRepr() == "a + (-∞)"
    assert (a + gp.SpecialValues.EPS).unicodeRepr() == "a + EPS"
    assert (a + gp.SpecialValues.NA).unicodeRepr() == "a + NA"
    assert gp.Number(-2).unicodeRepr() == "-2"


def test_unicode_operations():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)
    b = gp.Parameter(m, "b", domain=i)
    p = gp.Parameter(m, "p")

    # The body of a big operator is parenthesized if it contains + or -
    assert gp.Sum(i, a[i] + b[i]).unicodeRepr() == "∑(i) (a[i] + b[i])"
    assert gp.Sum(i, a[i] * b[i]).unicodeRepr() == "∑(i) a[i] · b[i]"

    # The scope of a big operator extends to the right
    assert (gp.Sum(i, a[i]) * p).unicodeRepr() == "(∑(i) a[i]) · p"
    assert (gp.Sum(i, a[i]) + p).unicodeRepr() == "∑(i) a[i] + p"

    assert gp.Product(i, a[i]).unicodeRepr() == "∏(i) a[i]"
    assert gp.Smax(i, a[i]).unicodeRepr() == "max(i) a[i]"
    assert gp.Smin(i, a[i]).unicodeRepr() == "min(i) a[i]"
    assert gp.Sand(i, a[i] > 0).unicodeRepr() == "⋀(i) (a[i] > 0)"
    assert gp.Sor(i, a[i] > 0).unicodeRepr() == "⋁(i) (a[i] > 0)"  # noqa: RUF001

    # A condition applies to its whole operand
    assert (a[i] + 1).where[b[i] > 0].unicodeRepr() == "(a[i] + 1) | b[i] > 0"
    assert gp.Sum(i, a[i].where[b[i]]).unicodeRepr() == "∑(i) (a[i] | b[i])"

    # The conditions of all indices are kept
    j = gp.Set(m, "j")
    c = gp.Parameter(m, "c", domain=j)
    x = gp.Variable(m, "x", domain=[i, j])
    assert gp.Sum(
        (i.where[(a[i] > 0) | (b[i] > 0)], j.where[c[j] > 0]), x[i, j]
    ).unicodeRepr() == ("∑(i,j | (a[i] > 0 ∨ b[i] > 0) ∧ c[j] > 0) x[i,j]")  # noqa: RUF001


def test_unicode_math_functions():
    m = gp.Container()
    i = gp.Set(m, "i", records=["i_1"])
    a = gp.Parameter(m, "a", domain=i)
    x = gp.Variable(m, "x", domain=i)

    # Integer exponents are written as superscripts, others with a caret
    assert (x[i] ** 2).unicodeRepr() == "x[i]²"
    assert (x[i] ** -1).unicodeRepr() == "x[i]⁻¹"
    assert ((x[i] + 1) ** 2).unicodeRepr() == "(x[i] + 1)²"
    assert ((-x[i]) ** 2).unicodeRepr() == "(-x[i])²"
    assert ((x[i] ** 2) ** 3).unicodeRepr() == "(x[i]²)³"
    assert (x[i] ** a[i]).unicodeRepr() == "x[i]^a[i]"
    assert (x[i] ** (a[i] + 1)).unicodeRepr() == "x[i]^(a[i] + 1)"
    assert (2 ** x[i]).unicodeRepr() == "2^x[i]"
    assert ((x[i] ** a[i]) ** 2).unicodeRepr() == "(x[i]^a[i])²"
    assert gp.math.sqr(x[i] - 1).unicodeRepr() == "(x[i] - 1)²"
    assert (x.l[i] ** 2).unicodeRepr() == "x.l[i]²"
    assert gp.math.sqrt(x[i] + 1).unicodeRepr() == "√(x[i] + 1)"
    assert gp.math.abs(x[i]).unicodeRepr() == "|x[i]|"
    assert gp.math.floor(a[i]).unicodeRepr() == "⌊a[i]⌋"
    assert gp.math.ceil(a[i]).unicodeRepr() == "⌈a[i]⌉"
    assert gp.math.exp(x[i]).unicodeRepr() == "exp(x[i])"
    assert gp.math.log(x[i]).unicodeRepr() == "ln(x[i])"
    assert gp.math.log10(x[i]).unicodeRepr() == "log₁₀(x[i])"
    assert gp.math.Max(x[i], a[i]).unicodeRepr() == "max(x[i],a[i])"
    assert (a[i] % 3).unicodeRepr() == "mod(a[i],3)"
    assert gp.math.same_as(i, "i_1").unicodeRepr() == "sameAs(i,'i_1')"


def test_unicode_symbols():
    m = gp.Container()
    i = gp.Set(m, "i", records=["i_1"])
    t = gp.Set(m, "t", records=range(3))
    a = gp.Parameter(m, "my_param", domain=i)
    u = gp.Parameter(m, "u", domain="*")
    x = gp.Variable(m, "x", domain=t)

    # Names are not escaped and indices are bracketed
    assert a.unicodeRepr() == "my_param"
    assert a[i].unicodeRepr() == "my_param[i]"
    assert a["i_1"].unicodeRepr() == "my_param['i_1']"
    assert u[...].unicodeRepr() == "u['*']"
    assert x.up[t].unicodeRepr() == "x.up[t]"
    assert x[t.lag(1)].unicodeRepr() == "x[t - 1]"
    assert x[t.lead(2, "circular")].unicodeRepr() == "x[t ++ 2]"
    assert gp.Domain(i, t).unicodeRepr() == "i,t"
    assert gp.UNIVERSE.unicodeRepr() == "*"

    b = gp.Parameter(m, "b", domain=i)
    b[i] = gp.sparse(a[i])
    assert b._assignment.unicodeRepr() == "b[i] $= my_param[i]"


def test_unicode_equations():
    m = gp.Container()
    i = gp.Set(m, "i", records=["i1"])
    j = gp.Set(m, "j", records=["j1"])
    a = gp.Parameter(m, "a", domain=i)
    p = gp.Parameter(m, "p")
    x = gp.Variable(m, "x", domain=[i, j])

    e = gp.Equation(m, "e", domain=i)
    with pytest.raises(ValidationError):
        e.unicodeRepr()

    e[i].where[a[i] > 0] = gp.Sum(j, x[i, j]) <= 10
    assert e.unicodeRepr() == "∑(j) x[i,j] ≤ 10  ∀ i | a[i] > 0"

    f = gp.Equation(m, "f", domain=[i, j])
    f[i, "j1"] = x[i, "j1"] >= 0
    assert f.unicodeRepr() == "x[i,'j1'] ≥ 0  ∀ i | j = 'j1'"

    g = gp.Equation(m, "g")
    g[...].where[p > 0] = gp.Sum((i, j), x[i, j]) == p
    assert g.unicodeRepr() == "∑(i,j) x[i,j] = p  if p > 0"


def test_long_expressions_are_wrapped():
    from gamspy._algebra.expression import (
        GMS_MAX_LINE_LENGTH,
        LINE_LENGTH_OFFSET,
        Expression,
    )

    # GAMS caps line length, so long operands get a newline before the operand
    leaf = "z" * (GMS_MAX_LINE_LENGTH - LINE_LENGTH_OFFSET)
    expression = Expression(leaf, "+", leaf)

    assert expression.gamsRepr() == f"{leaf} +\n {leaf}"
    assert expression.latexRepr() == f"{leaf} +\n {leaf}"


def test_domain_as_expression_operand():
    from gamspy._algebra.domain import Domain
    from gamspy._algebra.expression import Expression

    m = gp.Container()
    i = gp.Set(m, "i", records=["a"])
    j = gp.Set(m, "j", records=["x"])

    expression = Expression(Domain(i, j), "+", 1)
    assert expression.gamsRepr() == "(i,j) + 1"
    # the domain contributes its sets to the expression domain
    assert expression.domain == [i, j]


def test_to_graph_card():
    pytest.importorskip("graphviz")
    m = gp.Container()
    i = gp.Set(m, "i", records=["a"])
    v = gp.Variable(m, "v", domain=[i])
    e = gp.Equation(m, "e", domain=[i])
    e[i] = v[i] == gp.Card(i)

    assert "label=card" in e.toGraph().source


def test_to_graph_math_operation():
    pytest.importorskip("graphviz")
    m = gp.Container()
    i = gp.Set(m, "i", records=["a"])
    v = gp.Variable(m, "v", domain=[i])
    b = gp.Parameter(m, "b", domain=[i], records=[("a", 4.0)])
    e = gp.Equation(m, "e", domain=[i])
    e[i] = v[i] == gp.math.sqrt(b[i])

    assert "label=sqrt" in e.toGraph().source


def test_to_graph_domain():
    pytest.importorskip("graphviz")
    from gamspy._algebra.domain import Domain
    from gamspy._algebra.expression import create_graph

    m = gp.Container()
    i = gp.Set(m, "i", records=["a"])
    j = gp.Set(m, "j", records=["x"])
    v = gp.Variable(m, "v", domain=[i])

    source = create_graph(v[i].where[Domain(i, j)] == 1).source
    assert "label=domain" in source


def test_to_value_on_non_scalar_expression():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b"])
    a = gp.Parameter(m, "a", domain=[i])
    b = gp.Parameter(m, "b", domain=[i])

    with pytest.raises(TypeError, match="non-scalar expressions"):
        (a[i] + b[i]).toValue()


def test_to_list_without_records():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=[i])
    b = gp.Parameter(m, "b", domain=[i])

    assert (a[i] + b[i]).toList() == []


def test_expression_ne_and_hash():
    m = gp.Container()
    i = gp.Set(m, "i")
    a = gp.Parameter(m, "a", domain=i)
    b = gp.Parameter(m, "b", domain=i)

    # the receiver has to be an Expression for Expression.__ne__ to run
    assert ((a[i] + b[i]) != 1).gamsRepr() == "a(i) + b(i) ne 1"

    expression = a[i] + b[i]
    assert hash(expression) == id(expression)


def test_set_expression_with_string_operand():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b"])
    s = gp.Set(m, "s", domain=[i], records=["a"])

    # "yes"/"no" act as sets in GAMS set algebra
    assert (s[i] + "yes").gamsRepr() == "s(i) + yes"


def test_set_expression_with_bool_operands():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b"])
    s = gp.Set(m, "s", domain=[i], records=["a"])

    # booleans are normalised to 0/1 and then to no/yes
    assert (True + s[i]).gamsRepr() == "yes + s(i)"
    assert (s[i] + True).gamsRepr() == "s(i) + yes"


def test_set_expression_with_non_set_operand():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b"])
    s = gp.Set(m, "s", domain=[i], records=["a"])
    a = gp.Parameter(m, "a", domain=[i])

    assert (s[i] + a[i]).gamsRepr() == "s(i) + a(i)"
    assert (s[i] + i.lag(1)).gamsRepr() == "s(i) + (i - 1)"


def test_shift_expression_with_set_operand():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b"])

    # a Set operand falls through to ordinary addition/subtraction instead of
    # shifting the lag/lead further
    assert (i.lead(1) + i).gamsRepr() == "i + 1 + i"
    assert (i.lag(1) - i).gamsRepr() == "i - 1 - i"

    # a plain number keeps shifting
    assert (i.lead(1) + 2).gamsRepr() == "i + 3"


def test_shift_expression_comparisons():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b"])

    assert (i.lead(1) >= 1).gamsRepr() == "i + 1 >= 1"
    assert (i.lead(1) <= 1).gamsRepr() == "i + 1 <= 1"


def test_find_symbols_in_nested_condition():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a"])
    v = gp.Variable(m, "v", domain=[i])
    b = gp.Parameter(m, "b", domain=[i], records=[("a", 4.0)])
    e = gp.Equation(m, "e", domain=[i])
    e[i] = v[i].where[b[i] > 1] == 1

    # the condition is an Expression, so its symbols are yielded from the nested traversal
    assert sorted(set(find_symbols_in_conditions(e._definition))) == ["b", "i"]


def test_find_symbols_in_all_function_arguments():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a"])
    x = gp.Variable(m, "x")
    y = gp.Variable(m, "y")
    z = gp.Variable(m, "z")
    p = gp.Parameter(m, "p", records=1)
    q = gp.Parameter(m, "q", records=1)

    e = gp.Equation(m, "e")
    e[...] = z == gp.math.Max(x + 1, y)
    assert sorted(set(find_symbols(e._definition))) == ["e", "x", "y", "z"]

    # conditions nested in function arguments and in the conditioned operand
    e[...] = z >= gp.math.Max(
        x, gp.Sum(i.where[gp.math.Max(1, p) > 0], y), (x + y).where[q]
    )
    assert sorted(set(find_symbols(e._definition))) == [
        "e",
        "i",
        "p",
        "q",
        "x",
        "y",
        "z",
    ]
    assert sorted(set(find_symbols_in_conditions(e._definition))) == ["p", "q"]


def test_shifted_index_domain():
    m = gp.Container()
    t = gp.Set(m, "t", records=["t1", "t2", "t3"])
    s = gp.Alias(m, "s", t)
    j = gp.Set(m, "j", records=["j1"])
    b = gp.Parameter(m, "b", domain=t, records=[("t1", 1), ("t2", 2), ("t3", 4)])
    c = gp.Parameter(m, "c", domain=[t, j], records=[("t2", "j1", 3)])

    expr = b[t] + b[t - 1]
    assert expr.domain == [t]
    assert expr.toList() == [["t1", 1.0], ["t2", 3.0], ["t3", 6.0]]
    assert expr[s].gamsRepr() == "b(s) + b(s - 1)"

    op = gp.Sum(t, b[t] - b[t.lag(1)])
    assert op.domain == []
    assert op.toValue() == 4

    op = gp.Sum(j, c[t + 1, j])
    assert op.domain == [t]
    assert op[s].gamsRepr() == "sum(j,c(s + 1,j))"

    i = gp.Set(m, "i", records=["i1", "i2"])
    y = gp.Parameter(m, "y", domain=[t, i], records=[("t1", "i1", 1), ("t2", "i2", 2)])
    w = gp.Parameter(
        m, "w", domain=[i, j], records=[("i1", "j1", 10), ("i2", "j1", 100)]
    )
    op = (y[t - 1, i] + y[t, i]) @ w
    assert op.gamsRepr() == "sum(i,(y(t - 1,i) + y(t,i)) * w(i,j))"
    assert op.toList() == [["t1", "j1", 10.0], ["t2", "j1", 210.0], ["t3", "j1", 200.0]]

    op = gp.Sum(i, y[t.lead(2, "circular"), i])
    assert op[s].gamsRepr() == "sum(i,y(s ++ 2,i))"

    assert expr[...].gamsRepr() == "b(t) + b(t - 1)"
    with pytest.raises(ValidationError):
        expr["t2"]


def test_float_operands_map_special_values():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b"])
    a = gp.Parameter(m, "a", domain=i)

    # ordinary floats are kept as they are
    assert (a[i] + 1.5).gamsRepr() == "a(i) + 1.5"
    assert (a[i] + 1e-300).gamsRepr() == "a(i) + 1e-300"
    assert (a[i] + 0.0).gamsRepr() == "a(i) + 0.0"

    # special values are mapped to their GAMS names
    assert (a[i] + -0.0).gamsRepr() == "a(i) + EPS"
    assert (a[i] + float("nan")).gamsRepr() == "a(i) + UNDF"
    assert (a[i] + gp.SpecialValues.NA).gamsRepr() == "a(i) + NA"
    assert (a[i] + float("inf")).gamsRepr() == "a(i) + INF"
    assert (a[i] + float("-inf")).gamsRepr() == "a(i) + (-INF)"


def test_index_expression_with_other_domain():
    m = gp.Container()
    i = gp.Set(m, "i", records=["a", "b"])
    j = gp.Set(m, "j", records=["x"])
    ii = gp.Alias(m, "ii", i)
    a = gp.Parameter(m, "a", domain=i)
    c = gp.Parameter(m, "c", domain=[i, j])

    expression = a[i] * c[i, j] + a[i]
    assert expression.domain == [i, j]

    # every position of i on both sides is replaced
    reindexed = expression[ii, "x"]
    assert reindexed.gamsRepr() == 'a(ii) * c(ii,"x") + a(ii)'
    assert reindexed.domain == [ii]

    assert expression[i, j].gamsRepr() == "a(i) * c(i,j) + a(i)"


def test_index_scalar_with_empty_tuple():
    m = gp.Container()
    s = gp.Parameter(m, "s")

    with pytest.raises(ValidationError, match="Scalar values can only be indexed"):
        s[()]

    assert s[...].gamsRepr() == "s"
