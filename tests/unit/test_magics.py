from __future__ import annotations

import numpy as np
import pytest

import gamspy as gp
import gamspy._algebra.expression as expression
from gamspy import Container, Parameter, Set, Variable
from gamspy.exceptions import ValidationError
from gamspy.math import sqr

pytestmark = pytest.mark.unit


def test_magics(transport):
    m, markets, demands = transport.container, transport.markets, transport.demands
    i = Set(m, name="i", records=markets)

    b = Parameter(m, name="b", domain=[i], records=demands)

    x = Variable(m, name="x", domain=[i], type="Positive")

    # ADD
    # Parameter + Variable, Variable + Parameter,
    # Parameter + builtin, builtin + Parameter
    op1 = b[i] + x[i]
    assert op1.gamsRepr() == "b(i) + x(i)"
    op2 = x[i] + b[i]
    assert op2.gamsRepr() == "x(i) + b(i)"
    op3 = b[i] + 5
    assert op3.gamsRepr() == "b(i) + 5"
    op4 = 5 + b[i]
    assert op4.gamsRepr() == "5 + b(i)"

    # SUB
    # Parameter - Variable, Variable - Parameter,
    # Parameter - builtin, builtin - Parameter
    op1 = b[i] - x[i]
    assert op1.gamsRepr() == "b(i) - x(i)"
    op2 = x[i] - b[i]
    assert op2.gamsRepr() == "x(i) - b(i)"
    op3 = b[i] - 5
    assert op3.gamsRepr() == "b(i) - 5"
    op4 = 5 - b[i]
    assert op4.gamsRepr() == "5 - b(i)"

    # MUL
    # Parameter * Variable, Variable * Parameter,
    # Parameter * builtin, builtin * Parameter
    op1 = b[i] * x[i]
    assert op1.gamsRepr() == "b(i) * x(i)"
    op2 = x[i] * b[i]
    assert op2.gamsRepr() == "x(i) * b(i)"
    op3 = b[i] * -5
    assert op3.gamsRepr() == "b(i) * (-5)"
    op4 = -5 * b[i]
    assert op4.gamsRepr() == "(-5) * b(i)"

    # DIV
    # Parameter / Variable, Variable / Parameter,
    # Parameter / builtin, builtin / Parameter
    op1 = b[i] / x[i]
    assert op1.gamsRepr() == "b(i) / x(i)"
    op2 = x[i] / b[i]
    assert op2.gamsRepr() == "x(i) / b(i)"
    op3 = b[i] / 5
    assert op3.gamsRepr() == "b(i) / 5"
    op4 = 5 / b[i]
    assert op4.gamsRepr() == "5 / b(i)"

    # POW
    # Parameter ** Variable, Variable ** Parameter
    op1 = b[i] ** x[i]
    assert op1.gamsRepr() == "rPower(b(i),x(i))"
    op2 = x[i] ** b[i]
    assert op2.gamsRepr() == "rPower(x(i),b(i))"

    # Set/Parameter/Variable ** 2
    op1 = i**2
    assert op1.gamsRepr() == "power(i,2)"
    op2 = b[i] ** 2
    assert op2.gamsRepr() == "power(b(i),2)"
    op3 = x[i] ** 2
    assert op3.gamsRepr() == "power(x(i),2)"

    # Set/Parameter/Variable ** 0.5
    op1 = i**0.5
    assert op1.gamsRepr() == "sqrt(i)"
    op2 = b[i] ** 0.5
    assert op2.gamsRepr() == "sqrt(b(i))"
    op3 = x[i] ** 0.5
    assert op3.gamsRepr() == "sqrt(x(i))"

    m = Container()
    j = Parameter(m, "j", records=5)
    k = Parameter(m, "k", records=2)
    l = Parameter(m, "l")

    l[...] = (j**k) ** 0.5
    assert l.toValue() == 5.0

    # AND
    # Parameter and Variable, Variable and Parameter
    op1 = b[i] & x[i]
    assert op1.gamsRepr() == "b(i) and x(i)"
    op2 = x[i] & b[i]
    assert op2.gamsRepr() == "x(i) and b(i)"

    # RAND
    op1 = 5 & b[i]
    assert op1.gamsRepr() == "5 and b(i)"

    # OR
    # Parameter or Variable, Variable or Parameter
    op1 = b[i] | x[i]
    assert op1.gamsRepr() == "b(i) or x(i)"
    op2 = x[i] | b[i]
    assert op2.gamsRepr() == "x(i) or b(i)"

    # ROR
    op1 = 5 | b[i]
    assert op1.gamsRepr() == "5 or b(i)"

    # XOR
    # Parameter xor Variable, Variable xor Parameter
    op1 = b[i] ^ x[i]
    assert op1.gamsRepr() == "b(i) xor x(i)"
    op2 = x[i] ^ b[i]
    assert op2.gamsRepr() == "x(i) xor b(i)"

    # RXOR
    op1 = 5 ^ x[i]
    assert op1.gamsRepr() == "5 xor x(i)"

    # OR and XOR have the same precedence in GAMS
    op1 = b[i] | (x[i] ^ b[i])
    assert op1.gamsRepr() == "b(i) or (x(i) xor b(i))"
    op2 = (b[i] | x[i]) ^ b[i]
    assert op2.gamsRepr() == "b(i) or x(i) xor b(i)"
    op3 = b[i] ^ (x[i] | b[i])
    assert op3.gamsRepr() == "b(i) xor (x(i) or b(i))"

    one = Parameter(m, "one", records=1)
    xor_result = Parameter(m, "xor_result")
    xor_result[...] = one | (one ^ one)
    assert xor_result.toValue() == 1

    # LT
    # Parameter < Variable, Variable < Parameter
    op1 = b[i] < x[i]
    assert op1.gamsRepr() == "b(i) < x(i)"
    op2 = x[i] < b[i]
    assert op2.gamsRepr() == "x(i) < b(i)"

    # LE
    # Parameter <= Variable, Variable <= Parameter
    op1 = b[i] <= x[i]
    assert op1.gamsRepr() == "b(i) =l= x(i)"
    op2 = x[i] <= b[i]
    assert op2.gamsRepr() == "x(i) =l= b(i)"

    # GT
    # Parameter > Variable, Variable > Parameter
    op1 = b[i] > x[i]
    assert op1.gamsRepr() == "b(i) > x(i)"
    op2 = x[i] > b[i]
    assert op2.gamsRepr() == "x(i) > b(i)"

    # GE
    # Parameter >= Variable, Variable >= Parameter
    op1 = b[i] >= x[i]
    assert op1.gamsRepr() == "b(i) =g= x(i)"
    op2 = x[i] >= b[i]
    assert op2.gamsRepr() == "x(i) =g= b(i)"

    # NE
    # Parameter != Variable, Variable != Parameter
    op1 = b[i] != x[i]
    assert op1.gamsRepr() == "b(i) ne x(i)"
    op2 = x[i] != b[i]
    assert op2.gamsRepr() == "x(i) ne b(i)"

    # E
    # Parameter == Variable, Variable == Parameter
    op1 = b[i] == x[i]
    assert op1.gamsRepr() == "b(i) =e= x(i)"
    op2 = x[i] == b[i]
    assert op2.gamsRepr() == "x(i) =e= b(i)"
    op3 = b[i] == b[i]
    assert op3.gamsRepr() == "b(i) eq b(i)"

    # not
    # not Parameter/Variable
    op1 = ~b[i]
    assert op1.gamsRepr() == "(not b(i))"
    op2 = ~x[i]
    assert op2.gamsRepr() == "(not x(i))"

    # unary
    op1 = -(b[i] + x[i])
    assert op1.gamsRepr() == "(-(b(i) + x(i)))"
    op2 = -(x[i] + b[i])
    assert op2.gamsRepr() == "(-(x(i) + b(i)))"
    assert isinstance(-sqr(k), expression.Expression)
    assert -sqr(k).toValue() == -4

    # Negative numbers need paranthesis: e.g. 3 + -7 does not work in GAMS
    assert (3 + gp.Number(-7)).gamsRepr()

    with pytest.raises(TypeError):
        gp.Number("bla")

    m = gp.Container()
    a = gp.Parameter(m)
    a[...] = gp.Number(2) != 0
    assert a.toValue() == 1


def test_mod_with_number_on_left():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    b = Parameter(m, "b", domain=i, records=[("i1", 3), ("i2", 4)])
    x = Variable(m, "x", domain=i)

    assert (7 % b[i]).gamsRepr() == "mod(7,b(i))"
    assert (7.5 % x[i]).gamsRepr() == "mod(7.5,x(i))"

    c = Parameter(m, "c", domain=i)
    c[i] = 7 % b[i]
    assert c.toList() == [("i1", 1.0), ("i2", 3.0)]


def test_numpy_scalar_operands():
    m = Container()
    i = Set(m, "i", records=["i1", "i2"])
    b = Parameter(m, "b", domain=i, records=[("i1", 1), ("i2", 2)])
    x = Variable(m, "x", domain=i)

    # NumPy scalar on the left: NumPy defers to the GAMSPy operator.
    assert (np.float64(2) * x[i]).gamsRepr() == "2.0 * x(i)"
    assert (np.int64(2) + b[i]).gamsRepr() == "2 + b(i)"
    assert (np.float64(2) >= x[i]).gamsRepr() == "x(i) =l= 2.0"
    assert (np.int64(2) == x[i]).gamsRepr() == "x(i) =e= 2"
    assert (np.int64(7) % b[i]).gamsRepr() == "mod(7,b(i))"
    assert (np.int64(2) ** b[i]).gamsRepr() == "rPower(2,b(i))"

    # NumPy scalars that are not Python floats on the right.
    assert (x[i] * np.int64(2)).gamsRepr() == "x(i) * 2"
    assert (x[i] >= np.int32(2)).gamsRepr() == "x(i) =g= 2"
    assert (x[i] - np.float32(0.5)).gamsRepr() == "x(i) - 0.5"
    assert (b[i] + np.float32("inf")).gamsRepr() == "b(i) + INF"

    e = gp.Equation(m, "e", domain=i)
    e[i] = np.int64(2) * x[i] >= np.int64(1)
    assert e.getDefinition() == "e(i) .. 2 * x(i) =g= 1;"

    c = Parameter(m, "c", domain=i)
    c[i] = np.int64(3) * b[i] + np.float64(0.5)
    assert c.toList() == [("i1", 3.5), ("i2", 6.5)]

    # NumPy arrays are not scalars and cannot be used as operands.
    arr = np.array([1, 2])
    with pytest.raises(ValidationError, match="NumPy arrays"):
        _ = arr * x[i]
    with pytest.raises(ValidationError, match="NumPy arrays"):
        _ = x[i] >= arr
