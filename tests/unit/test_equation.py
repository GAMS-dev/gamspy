from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import gamspy as gp
import gamspy._symbols.implicits as implicits
from gamspy import (
    Alias,
    Card,
    Container,
    Equation,
    EquationType,
    Model,
    Options,
    Ord,
    Parameter,
    Problem,
    Product,
    Sense,
    Set,
    Sum,
    Variable,
)
from gamspy.exceptions import ValidationError
from gamspy.math import sqr

pytestmark = pytest.mark.unit


def test_equation_creation(transport):
    m = transport.container
    # no name is fine now
    e1 = Equation(m)
    m.addEquation()
    with pytest.raises(ValidationError):
        _ = e1.getDefinition()

    # non-str type name
    with pytest.raises(TypeError):
        Equation(m, 5)

    # no container
    with pytest.raises(ValidationError):
        Equation()

    # non-container type container
    with pytest.raises(TypeError):
        Equation(5, "j")

    # try to create a symbol with same name but different type
    _ = Set(m, "i")
    with pytest.raises(TypeError):
        Equation(m, "i")

    # get already created symbol
    j1 = Equation(m, "j")
    j2 = Equation(m, "j")
    assert id(j1) == id(j2)

    # Equation and domain containers are different
    m2 = Container()
    set1 = Set(m, "set1")
    with pytest.raises(ValidationError):
        _ = Equation(m2, "eq1", domain=[set1])


def test_equation_types(transport):
    m = transport.container
    # Prepare data
    canning_plants = ["seattle", "san-diego"]

    x = Variable(
        m,
        name="x",
        domain=[],
        records={"lower": 1.0, "level": 1.5, "upper": 3.75},
    )

    i = Set(m, name="i", records=canning_plants, description="Canning Plants")

    c = Parameter(m, name="c", domain=[i], records=np.array([0.5, 0.6]))

    d = Parameter(m, name="d", records=0.5)
    eq1 = Equation(m, "eq1", type="nonbinding")
    eq1[...] = (x - d) == 0
    assert eq1.getDefinition() == "eq1 .. x - d =n= 0;"
    assert eq1.type == "nonbinding"

    y = Variable(m, "y", domain=[i])
    eq2 = Equation(m, "eq2", domain=[i], type="nonbinding")
    eq2[i] = (y[i] - c[i]) == 0
    assert eq2.getDefinition() == "eq2(i) .. y(i) - c(i) =n= 0;"

    eq2[i] = (y[i] - c[i]) == 0
    assert eq2.getDefinition() == "eq2(i) .. y(i) - c(i) =n= 0;"

    # eq
    eq3 = Equation(m, "eq3", domain=[i])
    eq3[i] = y[i] == c[i]
    assert eq3.type == "eq"

    # geq
    eq4 = Equation(m, "eq4", domain=[i])
    eq4[i] = y[i] >= c[i]
    assert eq4.type == "eq"

    # leq
    eq5 = Equation(m, "eq5", domain=[i])
    eq5[i] = y[i] <= c[i]
    assert eq5.type == "eq"

    eq6 = Equation(m, "eq6", type=EquationType.REGULAR, domain=[i])
    assert eq6.type == "eq"

    assert EquationType.values() == [
        "regular",
        "nonbinding",
        "external",
        "boolean",
    ]

    eq6 = Equation(m, "eq6", domain=[i])
    with pytest.raises(ValidationError):
        eq6[i] = y[i] - c[i]


def test_nonbinding(transport):
    m = transport.container
    x = Variable(m, "x")
    e = Equation(m, "e", definition=x == 0, type="NONBINDING")
    assert e.getDefinition() == "e .. x =n= 0;"

    x1 = Variable(m, "x1")
    e1 = Equation(m, "e1", definition=x1 >= 0, type="NONBINDING")
    assert e1.getDefinition() == "e1 .. x1 =g= 0;"

    x2 = Variable(m, "x2")
    e2 = Equation(m, "e2", definition=x2 <= 0, type="NONBINDING")
    assert e2.getDefinition() == "e2 .. x2 =l= 0;"

    c = Parameter(m, "c")
    f = Equation(m, "f", type="nonbinding")
    f[...] = x - c
    assert f.getDefinition() == "f .. x - c =n= 0;"


def test_equation_declaration(transport):
    m = transport.container
    # Check if the name is reserved
    with pytest.raises(ValidationError):
        Equation(m, "set")

    # Prepare data
    canning_plants = ["seattle", "san-diego"]
    markets = ["new-york", "chicago", "topeka"]

    i = Set(m, name="i", records=canning_plants, description="Canning Plants")
    j = Set(m, name="j", records=markets, description="Markets")

    # Equation declaration without an index
    cost = Equation(m, name="cost", description="define objective function")
    assert cost.gamsRepr() == "cost"
    assert cost.getDeclaration() == 'Equation cost "define objective function" / /;'

    # Equation declaration with an index
    supply = Equation(
        m,
        name="supply",
        domain=[i],
        description="observe supply limit at plant i",
    )
    assert supply.gamsRepr() == "supply(i)"
    assert (
        supply.getDeclaration()
        == 'Equation supply(i) "observe supply limit at plant i" / /;'
    )

    # Equation declaration with more than one index
    bla = Equation(m, name="bla", domain=[i, j], description="some text")
    assert bla.gamsRepr() == "bla(i,j)"
    assert bla.getDeclaration() == 'Equation bla(i,j) "some text" / /;'

    u = Set(m, "u")
    v = Alias(m, "v", alias_with=u)
    e = Set(m, "e", domain=[u, v])
    eq = Equation(m, "eq", domain=[u, v])
    assert eq[e[u, v]].gamsRepr() == "eq(e(u,v))"


def test_equation_definition(transport):
    m, canning_plants, capacities, distances = (
        transport.container,
        transport.canning_plants,
        transport.capacities,
        transport.distances,
    )
    i = Set(m, name="i", records=canning_plants, description="Canning Plants")
    j = Set(
        m,
        name="j",
        records=["new-york", "chicago", "topeka"],
        description="Markets",
    )

    # Params
    a = Parameter(m, name="a", domain=[i], records=capacities)
    d = Parameter(m, name="d", domain=[i, j], records=distances)
    c = Parameter(m, name="c", domain=[i, j])
    c[i, j] = 90 * d[i, j] / 1000

    x = Variable(m, name="x", domain=[i, j], type="Positive")
    z = Variable(m, name="z")

    # Equation definition without an index
    cost = Equation(m, name="cost", description="define objective function")
    cost[...] = Sum((i, j), c[i, j] * x[i, j]) == z
    with pytest.raises(TypeError):
        cost.records = 5

    assert cost.getDefinition() == "cost .. sum((i,j),c(i,j) * x(i,j)) =e= z;"

    # Equation definition with an index
    supply = Equation(
        m,
        name="supply",
        domain=[i],
        description="observe supply limit at plant i",
        definition=Sum(j, x[i, j]) <= a[i],
    )
    assert supply.getDefinition() == "supply(i) .. sum(j,x(i,j)) =l= a(i);"

    # Equation definition with more than one index
    bla = Equation(
        m,
        name="bla",
        domain=[i, j],
        description="observe supply limit at plant i",
    )
    bla[i, j] = x[i, j] <= a[i]
    assert bla.getDefinition() == "bla(i,j) .. x(i,j) =l= a(i);"

    bla[i, "topeka"] = x[i, "topeka"] <= a[i]
    assert bla.getDefinition() == 'bla(i,"topeka") .. x(i,"topeka") =l= a(i);'

    # Equation definition in constructor
    cost2 = Equation(
        m,
        name="cost2",
        description="define objective function",
        definition=Sum((i, j), c[i, j] * x[i, j]) == z,
    )
    assert cost2.getDefinition() == "cost2 .. sum((i,j),c(i,j) * x(i,j)) =e= z;"

    # Equation definition in addEquation
    cost3 = m.addEquation(
        name="cost3",
        description="define objective function",
        definition=Sum((i, j), c[i, j] * x[i, j]) == z,
    )
    assert cost3.getDefinition() == "cost3 .. sum((i,j),c(i,j) * x(i,j)) =e= z;"

    # eq[bla][...] test
    bla2 = Equation(
        m,
        name="bla2",
        domain=[i, j],
        description="observe supply limit at plant i",
    )
    bla2[i, j] = x[i, j] <= a[i]
    assert bla2.getDefinition() == "bla2(i,j) .. x(i,j) =l= a(i);"

    # eq[bla] with different domain
    with pytest.raises(ValidationError):
        _ = Equation(
            m,
            name="bla3",
            domain=[i, j],
            description="observe supply limit at plant i",
            definition=x[i, j] <= a[i],
            definition_domain=[i, "bla"],
        )

    m = Container()
    g = Set(m, name="g", records=[str(i) for i in range(1, 4)])
    t1 = Set(m, name="t1", records=[str(i) for i in range(1, 4)])
    t2 = Set(m, name="t2", records=[str(i) for i in range(1, 4)])

    eStartNaive = Equation(m, name="eStartNaive", domain=[g, t1])
    pMinDown = Parameter(m, name="pMinDown", domain=[g, t1])
    vStart = Parameter(m, name="vStart", domain=[g, t2])

    eStartNaive[g, t1] = (
        Sum(
            t2.where[(Ord(t1) >= Ord(t2)) & (Ord(t2) > Ord(t1) - pMinDown[g, t1])],
            vStart[g, t2],
        )
        <= 1
    )
    assert (
        eStartNaive.getDefinition()
        == "eStartNaive(g,t1) .. sum(t2 $ (ord(t1) >= ord(t2) and ord(t2) > ord(t1) - pMinDown(g,t1)),vStart(g,t2)) =l= 1;"
    )

    m = Container()
    i = Set(m, "i")
    j = Set(m, "j")

    a = Parameter(m, name="a", domain=[i, j])
    b = Parameter(m, name="b", domain=[i, j])
    c = Variable(m, name="c", domain=[i, j])
    assign_1 = Equation(m, name="assign_1", domain=[i, j])
    assign_1[...] = a[i, j] == b[i, j] + c[i, j]
    assert assign_1.getDefinition() == "assign_1(i,j) .. a(i,j) =e= b(i,j) + c(i,j);"

    m = Container()
    k = Set(m, "k")

    a = Parameter(m, name="a")
    b = Variable(m, name="b", domain=[k])
    c = Parameter(m, name="c", domain=[k])
    assign_1 = Equation(m, name="assign_1")

    assign_1[...] = a == Sum(k, b[k] * c[k])
    assert assign_1.getDefinition() == "assign_1 .. a =e= sum(k,b(k) * c(k));"

    i = Set(m, "i", records=["OJ", "1M"])
    x = Variable(m, "x", domain=i)
    drinking_eqn = m.addEquation(
        "drinking_eqn",
        description="Don't drink too much",
        definition=x["OJ"] + x["1M"] <= 3,
    )
    assert drinking_eqn.getDefinition() == 'drinking_eqn .. x("OJ") + x("1M") =l= 3;'

    s = m.addVariable("s", "free", description="Surplus variable for drinking_eqn")
    drinking_eqn = m.addEquation(
        "drinking_eqn",
        description="Don't drink too much",
        definition=x["OJ"] + x["1M"] <= 3 + s,
    )
    assert (
        drinking_eqn.getDefinition() == 'drinking_eqn .. x("OJ") + x("1M") =l= 3 + s;'
    )


def test_equation_attributes(transport):
    m = transport.container
    pi = Equation(m, "pi")

    assert hasattr(pi, "l") and isinstance(pi.l, implicits.ImplicitParameter)
    assert pi.l.gamsRepr() == "pi.l"

    assert hasattr(pi, "m") and isinstance(pi.m, implicits.ImplicitParameter)
    assert pi.m.gamsRepr() == "pi.m"

    assert hasattr(pi, "lo") and isinstance(pi.lo, implicits.ImplicitParameter)
    assert pi.lo.gamsRepr() == "pi.lo"

    assert hasattr(pi, "up") and isinstance(pi.up, implicits.ImplicitParameter)
    assert pi.up.gamsRepr() == "pi.up"

    assert hasattr(pi, "scale") and isinstance(pi.scale, implicits.ImplicitParameter)
    assert pi.scale.gamsRepr() == "pi.scale"

    assert hasattr(pi, "stage") and isinstance(pi.stage, implicits.ImplicitParameter)
    assert pi.stage.gamsRepr() == "pi.stage"

    assert hasattr(pi, "range") and isinstance(pi.range, implicits.ImplicitParameter)
    assert pi.range.gamsRepr() == "pi.range"

    assert hasattr(pi, "slacklo") and isinstance(
        pi.slacklo, implicits.ImplicitParameter
    )
    assert pi.slacklo.gamsRepr() == "pi.slacklo"

    assert hasattr(pi, "slackup") and isinstance(
        pi.slackup, implicits.ImplicitParameter
    )
    assert pi.slackup.gamsRepr() == "pi.slackup"

    assert hasattr(pi, "slack") and isinstance(pi.slack, implicits.ImplicitParameter)
    assert pi.slack.gamsRepr() == "pi.slack"

    assert hasattr(pi, "infeas") and isinstance(pi.infeas, implicits.ImplicitParameter)
    assert pi.infeas.gamsRepr() == "pi.infeas"


def test_equation_attributes_are_cached():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    e = Equation(m, "e", domain=i)

    attrs = ("l", "m", "lo", "up", "scale", "stage", "range")
    attrs += ("slacklo", "slackup", "slack", "infeas")
    for attr in attrs:
        assert getattr(e, attr) is getattr(e, attr)
        assert getattr(e, attr).domain == [i]


def test_scalar_attr_assignment(transport):
    m = transport.container
    a = Equation(m, "a")
    a.l = 5
    assert a._assignment.getDeclaration() == "a.l = 5;"

    a.m = 5
    assert a._assignment.getDeclaration() == "a.m = 5;"

    a.lo = 5
    assert a._assignment.getDeclaration() == "a.lo = 5;"

    a.up = 5
    assert a._assignment.getDeclaration() == "a.up = 5;"

    a.scale = 5
    assert a._assignment.getDeclaration() == "a.scale = 5;"

    a.stage = 5
    assert a._assignment.getDeclaration() == "a.stage = 5;"


def test_mcp_equation(transport):
    m = transport.container
    c = Parameter(m, name="c", domain=[], records=0.5)
    x = Variable(
        m,
        name="x",
        domain=[],
        records={"lower": 1.0, "level": 1.5, "upper": 3.75},
    )
    f = Equation(m, name="f", type="nonbinding")
    f[...] = (x - c) == 0

    assert f.getDefinition() == "f .. x - c =n= 0;"

    f2 = Equation(m, name="f2", type="nonbinding", definition=(x - c) == 0)
    assert f2.getDefinition() == "f2 .. x - c =n= 0;"

    f3 = Equation(m, name="f3", type="nonbinding", definition=(x - c) == 0)
    assert f3.getDefinition() == "f3 .. x - c =n= 0;"

    f4 = Equation(m, name="f4", definition=(x - c) == 0)
    assert f4.getDefinition() == "f4 .. x - c =e= 0;"

    model = Model(m, "mcp_model", "MCP", matches={f: x})
    model.solve()


def test_equation_assignment(transport):
    m = transport.container
    m = Container()

    i = Set(m, "i")
    j = Set(m, "j")
    a = Equation(m, "a", domain=[i])

    with pytest.raises(ValidationError):
        a[j] = 5

    m = Container()
    N = Parameter(m, "N", records=20)
    L = Parameter(m, "L", records=int(N.toValue()) / 2)
    v = Set(m, "v", records=range(1001))
    i = Set(m, "i", domain=[v])
    x = Variable(m, "x", "free", [v])
    y = Variable(m, "y", "free", [v])
    e = Equation(m, "e")
    e[...] = Sum(i.where[(i.val == L - 1)], sqr(x[i]) + sqr(y[i])) == 1
    assert (
        e.getDefinition()
        == "e .. sum(i $ (i.val eq L - 1),sqr(x(i)) + sqr(y(i))) =e= 1;"
    )


def test_assignment_dimensionality(transport):
    m = transport.container
    j1 = Set(m, "j1")
    j2 = Set(m, "j2")
    j3 = Equation(m, "j3", domain=[j1, j2])
    with pytest.raises(ValidationError):
        j3["bla"] = 5

    j4 = Set(m, "j4")

    with pytest.raises(ValidationError):
        j3[j1, j2, j4] = 5

    i = Set(m, name="i")
    ii = Set(m, name="ii", domain=[i])
    j = Set(m, name="j")
    jj = Set(m, name="jj", domain=[j])
    k = Set(m, name="k")
    kk = Set(m, name="kk", domain=[k])
    TSAM = Variable(m, name="TSAM", domain=[i, j])
    A = Variable(m, name="A", domain=[i, j])
    Y = Variable(m, name="Y", domain=[i, j])
    NONZERO = Set(m, name="NONZERO")
    SAMCOEF = Equation(
        m, name="SAMCOEF", domain=[i, j], description="define SAM coefficients"
    )

    with pytest.raises(ValidationError):
        SAMCOEF[ii, jj, kk].where[NONZERO[ii, jj]] = TSAM[ii, jj] == A[ii, jj] * Y[jj]


def test_type(transport):
    m = transport.container
    eq1 = Equation(m, "eq1")
    eq1.type = EquationType.REGULAR
    assert eq1.type == "eq"

    eq2 = Equation(m, "eq2")
    eq2.type = EquationType.BOOLEAN
    assert eq2.type == "boolean"

    eq3 = Equation(m, "eq3")
    eq3.type = EquationType.NONBINDING
    assert eq3.type == "nonbinding"


def test_uels_on_axes(transport):
    m = transport.container
    s = pd.Series(index=["a", "b", "c"], data=[i + 1 for i in range(3)])
    e = Equation(m, "e", "eq", domain=["*"], records=s, uels_on_axes=True)
    assert e.records.level.tolist() == [1, 2, 3]


def test_equation_listing(transport):
    m = transport.container
    m = Container()

    td_data = pd.DataFrame(
        [
            ["icbm", "2", 0.05],
            ["icbm", "6", 0.15],
            ["icbm", "7", 0.10],
            ["icbm", "8", 0.15],
            ["icbm", "9", 0.20],
            ["icbm", "18", 0.05],
            ["mrbm-1", "1", 0.16],
            ["mrbm-1", "2", 0.17],
            ["mrbm-1", "3", 0.15],
            ["mrbm-1", "4", 0.16],
            ["mrbm-1", "5", 0.15],
            ["mrbm-1", "6", 0.19],
            ["mrbm-1", "7", 0.19],
            ["mrbm-1", "8", 0.18],
            ["mrbm-1", "9", 0.20],
            ["mrbm-1", "10", 0.14],
            ["mrbm-1", "12", 0.02],
            ["mrbm-1", "14", 0.12],
            ["mrbm-1", "15", 0.13],
            ["mrbm-1", "16", 0.12],
            ["mrbm-1", "17", 0.15],
            ["mrbm-1", "18", 0.16],
            ["mrbm-1", "19", 0.15],
            ["mrbm-1", "20", 0.15],
            ["lr-bomber", "1", 0.04],
            ["lr-bomber", "2", 0.05],
            ["lr-bomber", "3", 0.04],
            ["lr-bomber", "4", 0.04],
            ["lr-bomber", "5", 0.04],
            ["lr-bomber", "6", 0.10],
            ["lr-bomber", "7", 0.08],
            ["lr-bomber", "8", 0.09],
            ["lr-bomber", "9", 0.08],
            ["lr-bomber", "10", 0.05],
            ["lr-bomber", "11", 0.01],
            ["lr-bomber", "12", 0.02],
            ["lr-bomber", "13", 0.01],
            ["lr-bomber", "14", 0.02],
            ["lr-bomber", "15", 0.03],
            ["lr-bomber", "16", 0.02],
            ["lr-bomber", "17", 0.05],
            ["lr-bomber", "18", 0.08],
            ["lr-bomber", "19", 0.07],
            ["lr-bomber", "20", 0.08],
            ["f-bomber", "10", 0.04],
            ["f-bomber", "11", 0.09],
            ["f-bomber", "12", 0.08],
            ["f-bomber", "13", 0.09],
            ["f-bomber", "14", 0.08],
            ["f-bomber", "15", 0.02],
            ["f-bomber", "16", 0.07],
            ["mrbm-2", "1", 0.08],
            ["mrbm-2", "2", 0.06],
            ["mrbm-2", "3", 0.08],
            ["mrbm-2", "4", 0.05],
            ["mrbm-2", "5", 0.05],
            ["mrbm-2", "6", 0.02],
            ["mrbm-2", "7", 0.02],
            ["mrbm-2", "10", 0.10],
            ["mrbm-2", "11", 0.05],
            ["mrbm-2", "12", 0.04],
            ["mrbm-2", "13", 0.09],
            ["mrbm-2", "14", 0.02],
            ["mrbm-2", "15", 0.01],
            ["mrbm-2", "16", 0.01],
        ]
    )

    wa_data = pd.DataFrame(
        [
            ["icbm", 200],
            ["mrbm-1", 100],
            ["lr-bomber", 300],
            ["f-bomber", 150],
            ["mrbm-2", 250],
        ]
    )

    tm_data = pd.DataFrame(
        [
            ["1", 30],
            ["6", 100],
            ["10", 40],
            ["14", 50],
            ["15", 70],
            ["16", 35],
            ["20", 10],
        ]
    )

    mv_data = pd.DataFrame(
        [
            ["1", 60],
            ["2", 50],
            ["3", 50],
            ["4", 75],
            ["5", 40],
            ["6", 60],
            ["7", 35],
            ["8", 30],
            ["9", 25],
            ["10", 150],
            ["11", 30],
            ["12", 45],
            ["13", 125],
            ["14", 200],
            ["15", 200],
            ["16", 130],
            ["17", 100],
            ["18", 100],
            ["19", 100],
            ["20", 150],
        ]
    )

    # Sets
    w = Set(
        m,
        name="w",
        records=["icbm", "mrbm-1", "lr-bomber", "f-bomber", "mrbm-2"],
        description="weapons",
    )
    t = Set(
        m,
        name="t",
        records=[str(i) for i in range(1, 21)],
        description="targets",
    )

    # Parameters
    td = Parameter(
        m, name="td", domain=[w, t], records=td_data, description="target data"
    )
    wa = Parameter(
        m,
        name="wa",
        domain=w,
        records=wa_data,
        description="weapons availability",
    )
    tm = Parameter(
        m,
        name="tm",
        domain=t,
        records=tm_data,
        description="minimum number of weapons per target",
    )
    mv = Parameter(
        m,
        name="mv",
        domain=t,
        records=mv_data,
        description="military value of target",
    )

    # Variables
    x = Variable(
        m,
        name="x",
        domain=[w, t],
        type="Positive",
        description="weapons assignment",
    )
    prob = Variable(m, name="prob", domain=t, description="probability for each target")

    # Equations
    maxw = Equation(m, name="maxw", domain=w, description="weapons balance")
    minw = Equation(
        m,
        name="minw",
        domain=t,
        description="minimum number of weapons required per target",
    )
    probe = Equation(m, name="probe", domain=t, description="probability definition")

    maxw[w] = Sum(t.where[td[w, t]], x[w, t]) <= wa[w]
    minw[t].where[tm[t]] = Sum(w.where[td[w, t]], x[w, t]) >= tm[t]
    probe[t] = prob[t] == 1 - Product(w.where[td[w, t]], (1 - td[w, t]) ** x[w, t])

    _ = Sum(t, mv[t] * prob[t])
    etd = Sum(
        t,
        mv[t] * (1 - Product(w.where[td[w, t]], (1 - td[w, t]) ** x[w, t])),
    )

    war = Model(
        m,
        name="war",
        equations=[maxw, minw],
        problem=Problem.NLP,
        sense=Sense.MAX,
        objective=etd,
    )

    x.l[w, t].where[td[w, t]] = wa[w] / Card(t)

    war.solve()
    with pytest.raises(ValidationError):
        _ = maxw.getEquationListing()

    war.solve(options=Options(equation_listing_limit=10))

    assert len(maxw.getEquationListing().split("\n")) == 5

    with pytest.raises(ValidationError):
        maxw.getEquationListing(filters=[["f-bomber"], ["bla"]])

    assert len(maxw.getEquationListing(filters=[["f-bomber"]]).split("\n")) == 1

    assert len(maxw.getEquationListing(n=2).split("\n")) == 2


def test_equation_listing2(transport):
    m = transport.container
    cont = Container()

    # Prepare data
    steel_plants = ["ahmsa", "fundidora", "sicartsa", "hylsa", "hylsap"]
    markets = ["mexico-df", "monterrey", "guadalaja"]
    commodities = [
        "pellets",
        "coke",
        "nat-gas",
        "electric",
        "scrap",
        "pig-iron",
        "sponge",
        "steel",
    ]
    final_products = ["steel"]
    intermediate_products = ["sponge", "pig-iron"]
    raw_materials = ["pellets", "coke", "nat-gas", "electric", "scrap"]
    processes = ["pig-iron", "sponge", "steel-oh", "steel-el", "steel-bof"]
    productive_units = [
        "blast-furn",
        "openhearth",
        "bof",
        "direct-red",
        "elec-arc",
    ]

    io_coefficients = pd.DataFrame(
        [
            ["pellets", "pig-iron", -1.58],
            ["pellets", "sponge", -1.38],
            ["coke", "pig-iron", -0.63],
            ["nat-gas", "sponge", -0.57],
            ["electric", "steel-el", -0.58],
            ["scrap", "steel-oh", -0.33],
            ["scrap", "steel-bof", -0.12],
            ["pig-iron", "pig-iron", 1.00],
            ["pig-iron", "steel-oh", -0.77],
            ["pig-iron", "steel-bof", -0.95],
            ["sponge", "sponge", 1.00],
            ["sponge", "steel-el", -1.09],
            ["steel", "steel-oh", 1.00],
            ["steel", "steel-el", 1.00],
            ["steel", "steel-bof", 1.00],
        ]
    )

    capacity_utilization = pd.DataFrame(
        [
            ["blast-furn", "pig-iron", 1.0],
            ["openhearth", "steel-oh", 1.0],
            ["bof", "steel-bof", 1.0],
            ["direct-red", "sponge", 1.0],
            ["elec-arc", "steel-el", 1.0],
        ]
    )

    capacities_of_units = pd.DataFrame(
        [
            ["blast-furn", "ahmsa", 3.25],
            ["blast-furn", "fundidora", 1.40],
            ["blast-furn", "sicartsa", 1.10],
            ["openhearth", "ahmsa", 1.50],
            ["openhearth", "fundidora", 0.85],
            ["bof", "ahmsa", 2.07],
            ["bof", "fundidora", 1.50],
            ["bof", "sicartsa", 1.30],
            ["direct-red", "hylsa", 0.98],
            ["direct-red", "hylsap", 1.00],
            ["elec-arc", "hylsa", 1.13],
            ["elec-arc", "hylsap", 0.56],
        ]
    )

    rail_distances = pd.DataFrame(
        [
            ["ahmsa", "mexico-df", 1204],
            ["ahmsa", "monterrey", 218],
            ["ahmsa", "guadalaja", 1125],
            ["ahmsa", "export", 739],
            ["fundidora", "mexico-df", 1017],
            ["fundidora", "guadalaja", 1030],
            ["fundidora", "export", 521],
            ["sicartsa", "mexico-df", 819],
            ["sicartsa", "monterrey", 1305],
            ["sicartsa", "guadalaja", 704],
            ["hylsa", "mexico-df", 1017],
            ["hylsa", "guadalaja", 1030],
            ["hylsa", "export", 521],
            ["hylsap", "mexico-df", 185],
            ["hylsap", "monterrey", 1085],
            ["hylsap", "guadalaja", 760],
            ["hylsap", "export", 315],
            ["import", "mexico-df", 428],
            ["import", "monterrey", 521],
            ["import", "guadalaja", 300],
        ]
    )

    product_prices = pd.DataFrame(
        [
            ["pellets", "domestic", 18.7],
            ["coke", "domestic", 52.17],
            ["nat-gas", "domestic", 14.0],
            ["electric", "domestic", 24.0],
            ["scrap", "domestic", 105.0],
            ["steel", "import", 150],
            ["steel", "export", 140],
        ]
    )

    demand_distribution = pd.DataFrame(
        [["mexico-df", 55], ["monterrey", 30], ["guadalaja", 15]]
    )

    dt = 5.209  # total demand for final goods in 1979
    rse = 40  # raw steel equivalence
    eb = 1.0  # export bound

    # Set
    i = Set(
        cont,
        name="i",
        records=pd.DataFrame(steel_plants),
        description="steel plants",
    )
    j = Set(cont, name="j", records=pd.DataFrame(markets), description="markets")
    c = Set(
        cont,
        name="c",
        records=pd.DataFrame(commodities),
        description="commidities",
    )
    cf = Set(
        cont,
        name="cf",
        records=pd.DataFrame(final_products),
        domain=c,
        description="final products",
    )
    ci = Set(
        cont,
        name="ci",
        records=pd.DataFrame(intermediate_products),
        domain=c,
        description="intermediate products",
    )
    cr = Set(
        cont,
        name="cr",
        records=pd.DataFrame(raw_materials),
        domain=c,
        description="raw materials",
    )
    p = Set(
        cont,
        name="p",
        records=pd.DataFrame(processes),
        description="processes",
    )
    m = Set(
        cont,
        name="m",
        records=pd.DataFrame(productive_units),
        description="productive units",
    )

    # Data
    a = Parameter(
        cont,
        name="a",
        domain=[c, p],
        records=io_coefficients,
        description="input-output coefficients",
    )
    b = Parameter(
        cont,
        name="b",
        domain=[m, p],
        records=capacity_utilization,
        description="capacity utilization",
    )
    k = Parameter(
        cont,
        name="k",
        domain=[m, i],
        records=capacities_of_units,
        description="capacities of productive units",
    )
    dd = Parameter(
        cont,
        name="dd",
        domain=j,
        records=demand_distribution,
        description="distribution of demand",
    )
    d = Parameter(cont, name="d", domain=[c, j], description="demand for steel in 1979")

    d["steel", j] = dt * (1 + rse / 100) * dd[j] / 100

    rd = Parameter(
        cont,
        name="rd",
        domain=["*", "*"],
        records=rail_distances,
        description="rail distances from plants to markets",
    )

    muf = Parameter(
        cont,
        name="muf",
        domain=[i, j],
        description="transport rate: final products",
    )
    muv = Parameter(cont, name="muv", domain=j, description="transport rate: imports")
    mue = Parameter(cont, name="mue", domain=i, description="transport rate: exports")

    muf[i, j] = (2.48 + 0.0084 * rd[i, j]).where[rd[i, j]]
    muv[j] = (2.48 + 0.0084 * rd["import", j]).where[rd["import", j]]
    mue[i] = (2.48 + 0.0084 * rd[i, "export"]).where[rd[i, "export"]]

    prices = Parameter(
        cont,
        name="prices",
        domain=[c, "*"],
        records=product_prices,
        description="product prices (us$ per unit)",
    )

    pdp = Parameter(cont, name="pd", domain=c, description="domestic prices")
    pv = Parameter(cont, name="pv", domain=c, description="import prices")
    pe = Parameter(cont, name="pe", domain=c, description="export prices")

    pdp[c] = prices[c, "domestic"]
    pv[c] = prices[c, "import"]
    pe[c] = prices[c, "export"]

    # Variable
    z = Variable(
        cont,
        name="z",
        domain=[p, i],
        type="Positive",
        description="process level",
    )
    x = Variable(
        cont,
        name="x",
        domain=[c, i, j],
        type="Positive",
        description="shipment of final products",
    )
    u = Variable(
        cont,
        name="u",
        domain=[c, i],
        type="Positive",
        description="purchase of domestic materials",
    )
    v = Variable(cont, name="v", domain=[c, j], type="Positive", description="imports")
    e = Variable(cont, name="e", domain=[c, i], type="Positive", description="exports")
    phipsi = Variable(cont, name="phipsi", description="raw material cost")
    philam = Variable(cont, name="philam", description="transport cost")
    phipi = Variable(cont, name="phipi", description="import cost")
    phieps = Variable(cont, name="phieps", description="export revenue")

    # Equation declaration
    mbf = Equation(
        cont,
        name="mbf",
        domain=[c, i],
        description="material balances: final products",
    )
    with pytest.raises(ValidationError):
        mbf.latexRepr()

    mbi = Equation(
        cont,
        name="mbi",
        domain=[c, i],
        description="material balances: intermediates",
    )
    mbr = Equation(
        cont,
        name="mbr",
        domain=[c, i],
        description="material balances: raw materials",
    )
    cc = Equation(cont, name="cc", domain=[m, i], description="capacity constraint")
    mr = Equation(cont, name="mr", domain=[c, j], description="market requirements")
    me = Equation(cont, name="me", domain=c, description="maximum export")
    apsi = Equation(cont, name="apsi", description="accounting: raw material cost")
    alam = Equation(cont, name="alam", description="accounting: transport cost")
    api = Equation(cont, name="api", description="accounting: import cost")
    aeps = Equation(cont, name="aeps", description="accounting: export cost")

    # Equation definition
    obj = phipsi + philam + phipi - phieps  # Total Cost

    mbf[cf, i] = Sum(p, a[cf, p] * z[p, i]) >= Sum(j, x[cf, i, j]) + e[cf, i]
    mbi[ci, i] = Sum(p, a[ci, p] * z[p, i]) >= 0
    mbr[cr, i] = Sum(p, a[cr, p] * z[p, i]) + u[cr, i] >= 0
    cc[m, i] = Sum(p, b[m, p] * z[p, i]) <= k[m, i]
    mr[cf, j] = Sum(i, x[cf, i, j]) + v[cf, j] >= d[cf, j]
    me[cf] = Sum(i, e[cf, i]) <= eb
    apsi[...] = phipsi == Sum((cr, i), pdp[cr] * u[cr, i])
    alam[...] = philam == Sum((cf, i, j), muf[i, j] * x[cf, i, j]) + Sum(
        (cf, j), muv[j] * v[cf, j]
    ) + Sum((cf, i), mue[i] * e[cf, i])
    api[...] = phipi == Sum((cf, j), pv[cf] * v[cf, j])
    aeps[...] = phieps == Sum((cf, i), pe[cf] * e[cf, i])

    mexss = Model(
        cont,
        name="mexss",
        equations=cont.getEquations(),
        problem="LP",
        sense=Sense.MIN,
        objective=obj,
    )

    mexss.solve(options=Options(equation_listing_limit=100))
    assert (
        len(mr.getEquationListing(filters=[["steel"], ["monterrey"]]).split("\n")) == 1
    )

    assert len(mr.getEquationListing(filters=[["steel"], []]).split("\n")) == 3


def test_alternative_syntax():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    e = Equation(m, "e", domain=i)

    assert e[i].l.gamsRepr() == "e.l(i)"
    assert e[i].m.gamsRepr() == "e.m(i)"
    assert e[i].lo.gamsRepr() == "e.lo(i)"
    assert e[i].up.gamsRepr() == "e.up(i)"
    assert e[i].scale.gamsRepr() == "e.scale(i)"
    assert e[i].stage.gamsRepr() == "e.stage(i)"
    assert e[i].range.gamsRepr() == "e.range(i)"
    assert e[i].slacklo.gamsRepr() == "e.slacklo(i)"
    assert e[i].slackup.gamsRepr() == "e.slackup(i)"
    assert e[i].slack.gamsRepr() == "e.slack(i)"

    e[i].l = 5
    assert e.getAssignment() == "e.l(i) = 5;"
    e[i].m = 5
    assert e.getAssignment() == "e.m(i) = 5;"
    e[i].lo = 5
    assert e.getAssignment() == "e.lo(i) = 5;"
    e[i].up = 5
    assert e.getAssignment() == "e.up(i) = 5;"
    e[i].scale = 5
    assert e.getAssignment() == "e.scale(i) = 5;"
    e[i].stage = 5
    assert e.getAssignment() == "e.stage(i) = 5;"

    j = Set(m, "j", records=["j1", "j2"])
    e2 = Equation(m, "e2", domain=[i, j])
    e2["i1", j].m = 5
    assert e2.getAssignment() == 'e2.m("i1",j) = 5;'
    e2["i2", "j2"].l = 2
    assert e2.getAssignment() == 'e2.l("i2","j2") = 2;'


def test_equation_tolist():
    m = gp.Container()
    i = gp.Set(m, "i", records=["seattle", "san-diego"])
    eq = gp.Equation(m, "eq", domain=[i])

    # Setting records using np.array updates the 'level' by default
    eq.setRecords(np.array([5.0, 10.0]))

    assert eq.toList() == [("seattle", 5.0), ("san-diego", 10.0)]

    # Empty Equation
    eq_empty = gp.Equation(m, "eq_empty", domain=[i])
    assert eq_empty.toList() == []


def test_equation_setrecords_scalar():
    m = gp.Container()
    eq = gp.Equation(m, "eq")

    # Set scalar Equation using float
    eq.setRecords(-15.0)
    assert eq.toValue() == -15.0

    # A zero level is left out of the records, so the scalar has no rows.
    eq.setRecords(np.array(0.0))
    assert eq.records is not None and eq.records.empty
    assert eq.toValue() == 0
    assert eq.toDense() == 0


def test_equation_setrecords_array():
    m = gp.Container()
    i = gp.Set(m, "i", records=["X", "Y", "Z"])
    eq = gp.Equation(m, "eq", domain=[i])

    # 1D array updates level
    eq.setRecords(np.array([1.0, 2.0, 3.0]))
    assert eq.toList() == [("X", 1.0), ("Y", 2.0), ("Z", 3.0)]


def test_equation_setrecords_dataframe():
    m = gp.Container()
    i = gp.Set(m, "i", records=["X", "Y"])
    j = gp.Set(m, "j", records=["A", "B"])
    eq = gp.Equation(m, "eq", domain=[i, j])

    # 2D Equation using DataFrame
    df = pd.DataFrame({"i": ["X", "Y"], "j": ["A", "B"], "level": [100.0, 200.0]})

    eq.setRecords(df)
    assert eq.toList() == [("X", "A", 100.0), ("Y", "B", 200.0)]


def test_equation_setrecords_clear():
    m = gp.Container()
    eq = gp.Equation(m, "eq")
    eq.setRecords(50.0)
    assert eq.records is not None

    # Clear
    eq.setRecords(None)
    assert eq.records is None


def test_implicit_equation_toDense():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    j = Set(m, "j", records=["j1", "j2", "j3"])
    k = Set(m, "k", records=["k1", "k2"])

    arr_2d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    p = Parameter(m, "p", domain=[i, j], records=arr_2d)
    arr_3d = np.arange(12).reshape((2, 3, 2)).astype(float)
    p3 = Parameter(m, "p3", domain=[i, j, k], records=arr_3d, uels_on_axes=True)

    v = Variable(m, "v", domain=[i, j])
    e = Equation(m, "e", domain=[i, j])
    e[i, j] = v[i, j] <= p[i, j]
    e.l[i, j] = p[i, j]
    e.m[i, j] = p[i, j] + 10
    e.up[i, j] = p[i, j] + 100
    e.lo[i, j] = p[i, j] - 100

    v3 = Variable(m, "v3", domain=[i, j, k])
    e3 = Equation(m, "e3", domain=[i, j, k])
    e3[i, j, k] = v3[i, j, k] <= p3[i, j, k]
    e3.l[i, j, k] = p3[i, j, k]

    # Full indexing returns the level by default.
    full = e[i, j].toDense()
    assert isinstance(full, np.ndarray)
    assert full.dtype == float
    assert np.array_equal(full, arr_2d)
    assert np.array_equal(e3[i, j, k].toDense(), arr_3d)

    # The column argument selects the attribute and agrees with the parent.
    for column in ("level", "marginal", "lower", "upper", "scale"):
        assert np.array_equal(e[i, j].toDense(column), e.toDense(column))
    assert np.array_equal(e[i, j].toDense("marginal"), arr_2d + 10)
    assert np.array_equal(e[i, j].toDense("upper"), arr_2d + 100)
    assert np.array_equal(e[i, j].toDense("lower"), arr_2d - 100)

    # Literal indices reduce the dimensionality.
    assert np.array_equal(e[i, "j2"].toDense(), arr_2d[:, 1])
    assert np.array_equal(e["i1", j].toDense(), arr_2d[0, :])
    assert np.array_equal(e[i, "j2"].toDense("marginal"), (arr_2d + 10)[:, 1])
    assert np.array_equal(e3[i, "j2", k].toDense(), arr_3d[:, 1, :])
    # All indices fixed -> 0-d scalar array.
    scalar = e["i2", "j3"].toDense()
    assert scalar.shape == ()
    assert scalar.item() == arr_2d[1, 2]

    # Parent without records -> array of zeros.
    f = Equation(m, "f", domain=[i, j])
    f[i, j] = v[i, j] <= p[i, j]
    assert np.allclose(f[i, j].toDense(), np.zeros((2, 3)))
    assert np.allclose(f[i, "j1"].toDense(), np.zeros(2))

    # Invalid column.
    with pytest.raises(TypeError, match="Argument 'column' must be type str"):
        e[i, j].toDense(column=123)
    with pytest.raises(TypeError, match="must be one of the following"):
        e[i, j].toDense(column="invalid_col")

    # The temporary parameters used internally must not leak into the container.
    assert set(m.data) == {"i", "j", "k", "p", "p3", "v", "e", "v3", "e3", "f"}


def test_implicit_equation_toValue():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    j = Set(m, "j", records=["j1", "j2", "j3"])

    arr_2d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    p = Parameter(m, "p", domain=[i, j], records=arr_2d)
    v = Variable(m, "v", domain=[i, j])
    e = Equation(m, "e", domain=[i, j])
    e[i, j] = v[i, j] <= p[i, j]
    e.l[i, j] = p[i, j]
    e.m[i, j] = p[i, j] + 10
    e.up[i, j] = p[i, j] + 100
    e.lo[i, j] = p[i, j] - 100

    # Fully indexed implicit equation -> scalar value (level by default).
    assert e["i1", "j2"].toValue() == arr_2d[0, 1]
    assert e["i2", "j3"].toValue() == arr_2d[1, 2]

    # The column argument selects the attribute.
    assert e["i1", "j2"].toValue("marginal") == arr_2d[0, 1] + 10
    assert e["i1", "j2"].toValue("upper") == arr_2d[0, 1] + 100
    assert e["i1", "j2"].toValue("lower") == arr_2d[0, 1] - 100

    # Non-scalar implicit equations are not supported.
    with pytest.raises(TypeError):
        e[i, j].toValue()
    with pytest.raises(TypeError):
        e[i, "j2"].toValue()

    # Invalid column.
    with pytest.raises(TypeError, match="Argument 'column' must be type str"):
        e["i1", "j2"].toValue(column=123)
    with pytest.raises(TypeError, match="must be one of the following"):
        e["i1", "j2"].toValue(column="invalid_col")

    # The temporary parameters used internally must not leak into the container.
    assert set(m.data) == {"i", "j", "p", "v", "e"}


def test_implicit_equation_toList():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    j = Set(m, "j", records=["j1", "j2", "j3"])

    arr_2d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    p = Parameter(m, "p", domain=[i, j], records=arr_2d)
    v = Variable(m, "v", domain=[i, j])
    e = Equation(m, "e", domain=[i, j])
    e[i, j] = v[i, j] <= p[i, j]
    e.l[i, j] = p[i, j]
    e.m[i, j] = p[i, j] + 10

    # Full indexing returns the level by default and matches the parent.
    assert e[i, j].toList() == e.toList()
    assert e[i, j].toList(["level", "marginal"]) == e.toList(["level", "marginal"])

    # Literal indices reduce the dimensionality.
    assert e[i, "j2"].toList() == [("i1", 2.0), ("i2", 5.0)]
    assert e[i, "j2"].toList("marginal") == [("i1", 12.0), ("i2", 15.0)]

    # All indices fixed -> scalar list (single column) / tuple list (multi).
    assert e["i2", "j3"].toList() == [6.0]
    assert e["i2", "j3"].toList(["level", "marginal"]) == [(6.0, 16.0)]

    # Invalid column.
    with pytest.raises(TypeError, match="must be type str or list"):
        e[i, j].toList(columns=123)
    with pytest.raises(TypeError, match="must be a subset of the following"):
        e[i, j].toList(columns="invalid_col")

    # Parent without records -> empty list.
    f = Equation(m, "f", domain=[i, j])
    f[i, j] = v[i, j] <= p[i, j]
    assert f[i, j].toList() == []
    assert f[i, "j1"].toList() == []

    # The temporary parameters used internally must not leak into the container.
    assert set(m.data) == {"i", "j", "p", "v", "e", "f"}


def test_nested_relation_in_definition():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    a = Parameter(m, "a", domain=i, records=[("i1", 2)])
    x = Variable(m, "x", domain=i)
    z = Variable(m, "z")

    e = Equation(m, "e", domain=i)
    e[i] = (a[i] >= 1) * x[i] == 2
    assert e.getDefinition() == "e(i) .. (a(i) >= 1) * x(i) =e= 2;"

    e[i] = x[i] - (a[i] <= 1) >= 0
    assert e.getDefinition() == "e(i) .. x(i) - (a(i) <= 1) =g= 0;"

    e[i] = x[i] == (a[i] >= 1)
    assert e.getDefinition() == "e(i) .. x(i) =e= (a(i) >= 1);"

    f = Equation(m, "f")
    f[...] = Sum(i, (a[i] >= 1) * x[i]) == z
    assert f.getDefinition() == "f .. sum(i,(a(i) >= 1) * x(i)) =e= z;"


def test_parameter_eq_variable_in_definition():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    p = Parameter(m, "p", records=2)
    q = Parameter(m, "q", domain=i, records=[("i1", 2)])
    z = Variable(m, "z")
    x = Variable(m, "x", domain=i)

    e = Equation(m, "e")
    e[...] = p == z
    assert e.getDefinition() == "e .. p =e= z;"

    e[...] = p == sqr(z)
    assert e.getDefinition() == "e .. p =e= sqr(z);"

    f = Equation(m, "f", domain=i)
    f[i] = q[i] == sqr(x[i])
    assert f.getDefinition() == "f(i) .. q(i) =e= sqr(x(i));"

    r = Parameter(m, "r", domain=i)
    r[i] = q[i] == p
    assert r.getAssignment() == "r(i) = q(i) eq p;"
    assert r.toList() == [("i1", 1.0)]

    g = Equation(m, "g", domain=i)
    g[i] = q[i] == x[i].where[q[i] > 0]
    assert g.getDefinition() == "g(i) .. q(i) =e= x(i) $ (q(i) > 0);"

    g[i] = p == x[i].where[q[i] > 0]
    assert g.getDefinition() == "g(i) .. p =e= x(i) $ (q(i) > 0);"

    g[i] = x.l[i] == x[i].where[q[i] > 0]
    assert g.getDefinition() == "g(i) .. x.l(i) =e= x(i) $ (q(i) > 0);"


def test_ord_card_compared_to_variable_in_definition():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    j = Alias(m, "j", i)
    q = Parameter(m, "q", domain=i, records=[("i1", 2)])
    x = Variable(m, "x", domain=i)

    e = Equation(m, "e", domain=i)
    e[i] = Ord(i) >= x[i]
    assert e.getDefinition() == "e(i) .. ord(i) =g= x(i);"

    e[i] = Ord(i) <= x[i] + 1
    assert e.getDefinition() == "e(i) .. ord(i) =l= x(i) + 1;"

    e[i] = Ord(i) == Sum(j, x[j])
    assert e.getDefinition() == "e(i) .. ord(i) =e= sum(j,x(j));"

    e[i] = Card(i) >= x[i].where[q[i] > 0]
    assert e.getDefinition() == "e(i) .. card(i) =g= x(i) $ (q(i) > 0);"

    e[i] = Card(i) == sqr(x[i])
    assert e.getDefinition() == "e(i) .. card(i) =e= sqr(x(i));"

    # Comparisons with data stay relational in conditions and assignments.
    r = Parameter(m, "r", domain=i)
    r[i] = Ord(i) >= 2
    assert r.getAssignment() == "r(i) = ord(i) >= 2;"
    assert r.toList() == [("i2", 1.0)]

    r[i] = gp.Number(1).where[Card(i) == Ord(i) + 0]
    assert r.getAssignment() == "r(i) = 1 $ (card(i) eq ord(i) + 0);"
    assert r.toList() == [("i2", 1.0)]


def test_scalar_equation_where_definition():
    m = Container()
    c = Parameter(m, "c", records=1)
    x = Variable(m, "x")

    e = Equation(m, "e")
    e.where[c > 0] = x >= 2
    assert e.getDefinition() == "e $ (c > 0) .. x =g= 2;"
    with pytest.raises(ValidationError, match="not assigned"):
        e.getAssignment()

    assert e.latexRepr() == "$\nx \\geq 2\\quad \\text{if } c > 0\n$"

    i = Set(m, "i", records=["i1", "i2"])
    y = Variable(m, "y", domain=i)
    f = Equation(m, "f", domain=i)
    f.where[c > 0] = y[i] >= 1
    assert f.getDefinition() == "f(i) $ (c > 0) .. y(i) =g= 1;"

    model = Model(
        m, equations=[e, f], problem="LP", sense="min", objective=x + Sum(i, y[i])
    )
    model.solve()
    assert x.toValue() == 2
    assert y.toList() == [("i1", 1.0), ("i2", 1.0)]
