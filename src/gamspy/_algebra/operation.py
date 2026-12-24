from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import override

import gamspy._algebra.condition as condition
import gamspy._algebra.domain as domain
import gamspy._algebra.expression as expression
import gamspy._algebra.operable as operable
import gamspy._symbols as syms
import gamspy._symbols.implicits as implicits
import gamspy._validation as validation
import gamspy.utils as utils
from gamspy._notation import LATEX, UNICODE
from gamspy._universe import is_universe
from gamspy.exceptions import GamspyException, ValidationError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import graphviz
    import pandas as pd

    from gamspy._algebra.expression import Expression
    from gamspy._notation import Notation
    from gamspy._symbols import Alias, Equation, Parameter, Set, Variable
    from gamspy._symbols.implicits import ImplicitSet
    from gamspy._types import OperableType, OperationIndexType, OperationRhsType


class Operation(operable.Operable):
    """
    Base class for different operations (Sum, Product etc.) over a domain.

    Parameters
    ----------
    domain : Set | Alias | ImplicitSet | Sequence[Set | Alias], Domain, Condition
    rhs : Operation
            | Expression
            | MathOp
            | Variable
            | Parameter
            | ImplicitVariable
            | ImplicitParameter
            | ImplicitSet
            | int
            | Ord
            | Card
            | bool

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=['i1','i2', 'i3'])
    >>> v = gp.Variable(m, "v")
    >>> e = gp.Equation(m, "e", type="eq")
    >>> d = gp.Parameter(m, "d", domain=[i], records=[("i1", 1), ("i2", 2), ("i3", 4)])
    >>> e[...] = gp.Sum(i, d[i]) <= v

    """

    def __init__(
        self, domain: OperationIndexType, rhs: OperationRhsType, op_name: str
    ) -> None:
        self.op_domain = utils._to_list(domain)  # ty: ignore[invalid-argument-type]
        if len(self.op_domain) < 1:
            raise ValidationError("Operation requires at least one index.")

        self.rhs = rhs
        self._op_name = op_name
        self.raw_domain = self._get_raw_domain()

        self._bare_op_domain = utils._get_set(self.raw_domain)
        self.container = self.raw_domain[0].container
        self.domain: list[Set | Alias] = []

        controlled = list(self._bare_op_domain)
        for elem in self._bare_op_domain:
            if isinstance(elem, implicits.ImplicitSet):
                controlled += [
                    member
                    for member in elem.domain
                    if isinstance(member, (syms.Set, syms.Alias))
                ]

        self._operation_indices: list[tuple[int, Set | Alias | ImplicitSet]] = []
        if isinstance(rhs, condition.Condition):
            rhs = rhs.conditioning_on  # ty: ignore[invalid-assignment]

        if not isinstance(rhs, (bool, float, int)):
            for i, x in enumerate(rhs.domain):  # ty: ignore[invalid-argument-type]
                if isinstance(x, expression.ShiftExpression):
                    x = x.parent

                controlling = next((elem for elem in controlled if elem is x), None)
                if controlling is None:
                    self.domain.append(x)  # ty: ignore[invalid-argument-type]
                else:
                    self._operation_indices.append((i, controlling))

        self.dimension: int = validation.get_dimension(self.domain)
        controlled_domain = controlled
        controlled_domain.extend(getattr(rhs, "controlled_domain", []))
        self.controlled_domain = list(set(controlled_domain))

    @property
    def where(self) -> condition.Condition:
        return condition.Condition(self)

    def __getitem__(self, indices: Sequence | str) -> Operation:
        domain = validation.validate_domain(self, indices)
        for index, controlling in self._operation_indices:
            domain.insert(index, controlling)

        if isinstance(self.rhs, (bool, float, int)):
            return Operation(self.op_domain, self.rhs, self._op_name)

        return Operation(self.op_domain, self.rhs[domain], self._op_name)  # ty: ignore[invalid-argument-type, not-subscriptable]

    def __bool__(self) -> bool:
        raise ValidationError(
            "An operation cannot be used as a truth value. Use toValue() instead."
        )

    def __len__(self) -> int:
        if self.records is not None:
            return len(self.records.index)

        return 0

    @property
    def records(self) -> pd.DataFrame | None:
        """
        Evaluates the operation and returns the resulting records.

        Returns
        -------
        pd.DataFrame | None

        Examples
        --------
        >>> import numpy as np
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["i1", "i2"])
        >>> a = gp.Parameter(m, "a", domain=i, records=np.array([1,2]))
        >>> gp.Sum(i, a[i]).records
           value
        0    3.0

        """
        if self.container is None:
            raise GamspyException(
                "Could not discover the container from the operation. Therefore, cannot call .records on this operation."
            )

        domain = []
        for elem in self.domain:
            if hasattr(elem, "dimension") and elem.dimension > 1:
                domain.extend(elem.domain)
            else:
                domain.append(elem)

        with self.container._temp_symbol(syms.Parameter, domain) as temp_param:
            temp_param[...] = self
            return temp_param.records

    def toValue(self) -> float:
        """
        Convenience method to return the records of the operation as a Python float. Only possible if there is a single record as a result of the operation.

        Returns
        -------
        float | None

        Examples
        --------
        >>> import numpy as np
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["i1", "i2"])
        >>> a = gp.Parameter(m, "a", domain=i, records=np.array([1,2]))
        >>> gp.Sum(i, a[i]).toValue()
        np.float64(3.0)

        """
        records = self.records
        if records is None:
            raise ValidationError(
                "Could not get the value of the operation. Please report to support@gams.com."
            )
        return records["value"][0]

    def toList(self) -> list:
        """
        Convenience method to return the records of the operation as a list.

        Returns
        -------
        list | None

        Examples
        --------
        >>> import numpy as np
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["i1", "i2"])
        >>> j = gp.Set(m, "j", records=["j1", "j2"])
        >>> a = gp.Parameter(m, "a", domain=[i, j], records=np.array([(1,2), (3,4)]))
        >>> gp.Sum(i, a[i, j]).toList()
        [['j1', 4.0], ['j2', 6.0]]

        """
        records = self.records
        if records is not None:
            return records.values.tolist()

        return []

    def _get_raw_domain(self) -> list[Set | Alias | ImplicitSet]:
        from gamspy.math import MathOp

        raw_domain = []
        for elem in self.op_domain:
            if is_universe(elem) or isinstance(elem, str):
                raise ValidationError(
                    f"`{elem}` is not a valid index for an operation."
                )

            if isinstance(elem, expression.ShiftExpression):
                raise ValidationError(
                    f"`{elem.gamsRepr()}` is a lag/lead operation and cannot be"
                    " used as an index of an operation. Use the set itself as"
                    " the index and the lag/lead operation in the expression."
                )

            if isinstance(elem, condition.Condition):
                if isinstance(
                    elem.conditioning_on,
                    (implicits.ImplicitSet, syms.Set, syms.Alias, MathOp),
                ):
                    raw_domain.append(elem.conditioning_on)
                elif isinstance(elem.conditioning_on, domain.Domain):
                    raw_domain += elem.conditioning_on.sets
            elif isinstance(elem, domain.Domain):
                raw_domain += elem.sets
            elif isinstance(elem, implicits.ImplicitSet):
                raw_domain.append(elem)
            else:
                raw_domain.append(elem)

        return raw_domain

    def _validate_operation(
        self, control_stack: list[Set | Alias | ImplicitSet]
    ) -> None:
        from gamspy.math import MathOp

        set_indices = []
        for elem in self.raw_domain:
            if isinstance(elem, MathOp):
                # A MathOp index (e.g. sameAs(t-1, v(tt))) is not itself a set;
                # it controls the sets that appear in its arguments. Unpack its
                # controlled sets instead.
                control_stack += [
                    member
                    for member in utils._unpack(elem.elements)
                    if isinstance(member, (syms.Set, syms.Alias))
                    and not utils.isin(member, control_stack)
                ]
                continue

            if isinstance(elem, implicits.ImplicitSet):
                control_stack += [
                    member
                    for member in elem.domain
                    if not utils.isin(member, control_stack)
                ] + [elem.parent]

            if utils.isin(elem, control_stack):
                raise ValidationError(f"Set {elem} is already in control")

            set_indices.append(elem)

        # Cannot validate definition if we are in a gp.Loop since the control
        # indices can be provided by the gp.Loop.
        if self.container._in_loop:
            return

        # The operation's own indices are now controlled; validate the body
        # against the extended stack.
        stack = control_stack + set_indices
        expression._validate_controlled(self.rhs, utils._unpack(stack))

    def _get_index_str(self) -> str:
        if len(self.op_domain) == 1:
            return self.op_domain[0].gamsRepr()

        return "(" + ",".join([index.gamsRepr() for index in self.op_domain]) + ")"

    def __eq__(self, other: OperableType) -> Expression:
        return expression.Expression(self, "=e=", other)

    def __ne__(self, other: OperableType) -> Expression:
        return expression.Expression(self, "ne", other)

    def __hash__(self) -> int:
        return id(self)

    def gamsRepr(self) -> str:
        """
        Representation of this operation in GAMS.

        Returns
        -------
        str

        Examples
        --------
        >>> import numpy as np
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=range(3))
        >>> a = gp.Parameter(m, "a", domain=i, records=np.array([3,5,7]))
        >>> print(gp.Sum(i, a[i]).gamsRepr())
        sum(i,a(i))

        """
        # Ex: sum((i,j), c(i,j) * x(i,j))
        output = f"{self._op_name}("

        index_str = self._get_index_str()

        output += index_str
        output += ","

        if isinstance(self.rhs, float):
            self.rhs = utils._map_special_values(self.rhs)

        if isinstance(self.rhs, bool):
            self.rhs = "yes" if self.rhs is True else "no"

        expression_str = (
            str(self.rhs)
            if isinstance(self.rhs, (bool, float, int, str))
            else expression.get_logical_gams_repr(self.rhs)
        )

        output += expression_str
        output += ")"

        return output

    def toGraph(self) -> graphviz.Digraph:
        """
        Return a ``graphviz.Digraph`` of this operation's tree.

        The operation (e.g. ``sum``) is drawn as a box with an edge to each
        index of its domain (labeled ``index``) and an edge to its body. Requires
        the optional ``graphviz`` dependency (``pip install gamspy[graph]``).

        Returns
        -------
        graphviz.Digraph

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=range(3))
        >>> a = gp.Parameter(m, "a", domain=i)
        >>> graph = gp.Sum(i, a[i]).toGraph()  # doctest: +SKIP

        """
        return expression.create_graph(self)

    def latexRepr(self) -> str:
        r"""
        Representation of this operation in Latex.

        Returns
        -------
        str

        Examples
        --------
        >>> import numpy as np
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=range(3))
        >>> a = gp.Parameter(m, "a", domain=i, records=np.array([3,5,7]))
        >>> print(gp.Sum(i, a[i]).latexRepr())
        \sum_{i} a_{i}

        """
        return self._math_repr(LATEX)

    def unicodeRepr(self) -> str:
        """
        Representation of this operation in mathematical notation with Unicode
        characters.

        Returns
        -------
        str

        Examples
        --------
        >>> import numpy as np
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=range(3))
        >>> a = gp.Parameter(m, "a", domain=i, records=np.array([3,5,7]))
        >>> print(gp.Sum(i.where[a[i] > 4], a[i]).unicodeRepr())
        ∑(i | a[i] > 4) a[i]

        """
        return self._math_repr(UNICODE)

    def _math_repr(self, notation: Notation) -> str:
        indices = []
        conditions = []
        for index in self.op_domain:
            if isinstance(index, condition.Condition):
                indices.append(index.conditioning_on)
                conditions.append(index.condition)
            else:
                indices.append(index)

        index_str = ",".join([index._math_repr(notation) for index in indices])

        if conditions:
            condition_strs = []
            for given_condition in conditions:
                condition_str, condition_prec, _ = expression.math_operand(
                    given_condition, notation
                )
                # The conditions of several indices are joined with a logical and.
                if (
                    len(conditions) > 1
                    and condition_prec < expression.PRECEDENCE["and"]
                ):
                    condition_str = f"({condition_str})"
                condition_strs.append(condition_str)

            and_str = f" {notation.operators['and']} "
            index_str += notation.such_that + and_str.join(condition_strs)

        expression_str, expression_prec, _ = expression.math_operand(self.rhs, notation)

        # A big operator binds tighter than + and -: sum_i (x_i + y_i)
        if expression_prec <= expression.PRECEDENCE["+"]:
            expression_str = f"({expression_str})"

        return notation.big_operator(self._op_name, index_str, expression_str)


class Sum(Operation):
    """
    Represents a sum operation over a domain.

    Parameters
    ----------
    domain : Set | Alias | ImplicitSet | Sequence[Set | Alias], Domain, Condition
    rhs : Operation
            | Expression
            | MathOp
            | ImplicitVariable
            | ImplicitParameter
            | int
            | bool
            | Variable
            | Parameter

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=['i1','i2', 'i3'])
    >>> v = gp.Variable(m, "v")
    >>> e = gp.Equation(m, "e", type="eq")
    >>> d = gp.Parameter(m, "d", domain=[i], records=[("i1", 1), ("i2", 2), ("i3", 4)])
    >>> e[...] = gp.Sum(i, d[i]) <= v

    Condition on several indices with ``Domain``, since a tuple has no ``where``:

    >>> j = gp.Set(m, "j", records=['j1','j2'])
    >>> link = gp.Set(m, "link", domain=[i, j], records=[("i1", "j1"), ("i3", "j2")])
    >>> x = gp.Variable(m, "x", domain=[i, j])
    >>> e[...] = gp.Sum(gp.Domain(i, j).where[link[i, j]], x[i, j]) <= v

    """

    def __init__(
        self, domain: OperationIndexType, expression: OperationRhsType
    ) -> None:
        super().__init__(domain, expression, "sum")

    def __repr__(self) -> str:
        return f"Sum(domain={self.domain}, expression={self.rhs})"

    @override
    def gamsRepr(self) -> str:
        """
        Representation of the Sum operation in GAMS language.

        Returns
        -------
        str

        Examples
        --------
        >>> from gamspy import Container, Set, Parameter, Variable, Sum
        >>> m = Container()
        >>> i = Set(m, "i", records=['i1','i2', 'i3'])
        >>> c = Parameter(m, "c", domain=i)
        >>> v = Variable(m, "v", domain=i)
        >>> Sum(i, c[i]*v[i]).gamsRepr()
        'sum(i,c(i) * v(i))'

        """
        repr = super().gamsRepr()
        return repr


class Product(Operation):
    """
    Represents a product operation over a domain.

    Parameters
    ----------
    domain : Set | Alias | ImplicitSet | Sequence[Set | Alias], Domain, Condition
    rhs : Operation
            | Expression
            | MathOp
            | ImplicitVariable
            | ImplicitParameter
            | int
            | bool
            | Variable
            | Parameter

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=['i1','i2', 'i3'])
    >>> v = gp.Variable(m, "v")
    >>> e = gp.Equation(m, "e", type="eq")
    >>> p = gp.Parameter(m, "p", domain=[i], records=[("i1", 1), ("i2", 2), ("i3", 4)])
    >>> e[...] = gp.Product(i, p[i]) <= v

    Condition on several indices with ``Domain``, since a tuple has no ``where``:

    >>> j = gp.Set(m, "j", records=['j1','j2'])
    >>> link = gp.Set(m, "link", domain=[i, j], records=[("i1", "j1"), ("i3", "j2")])
    >>> x = gp.Variable(m, "x", domain=[i, j])
    >>> e[...] = gp.Product(gp.Domain(i, j).where[link[i, j]], x[i, j]) <= v

    """

    def __init__(
        self, domain: OperationIndexType, expression: OperationRhsType
    ) -> None:
        super().__init__(domain, expression, "prod")

    def __repr__(self) -> str:
        return f"Product(domain={self.domain}, expression={self.rhs})"

    @override
    def gamsRepr(self) -> str:
        """
        Representation of the Product operation in GAMS language.

        Returns
        -------
        str

        Examples
        --------
        >>> from gamspy import Container, Set, Parameter, Variable, Product
        >>> m = Container()
        >>> i = Set(m, "i", records=['i1','i2', 'i3'])
        >>> c = Parameter(m, "c", domain=i)
        >>> v = Variable(m, "v", domain=i)
        >>> Product(i, c[i]*v[i]).gamsRepr()
        'prod(i,c(i) * v(i))'

        """
        repr = super().gamsRepr()
        return repr


class Smin(Operation):
    """
    Represents a smin operation over a domain.

    Parameters
    ----------
    domain : Set | Alias | ImplicitSet | Sequence[Set | Alias], Domain, Condition
    rhs : Operation
            | Expression
            | MathOp
            | ImplicitVariable
            | ImplicitParameter
            | int
            | bool
            | Variable
            | Parameter

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=['i1','i2', 'i3'])
    >>> v = gp.Variable(m, "v")
    >>> e = gp.Equation(m, "e", type="eq")
    >>> p = gp.Parameter(m, "p", domain=[i], records=[("i1", 1), ("i2", 2), ("i3", 4)])
    >>> e[...] = gp.Smin(i, p[i]) <= v

    Condition on several indices with ``Domain``, since a tuple has no ``where``:

    >>> j = gp.Set(m, "j", records=['j1','j2'])
    >>> link = gp.Set(m, "link", domain=[i, j], records=[("i1", "j1"), ("i3", "j2")])
    >>> x = gp.Variable(m, "x", domain=[i, j])
    >>> e[...] = gp.Smin(gp.Domain(i, j).where[link[i, j]], x[i, j]) <= v

    """

    def __init__(
        self, domain: OperationIndexType, expression: OperationRhsType
    ) -> None:
        super().__init__(domain, expression, "smin")

    def __repr__(self) -> str:
        return f"Smin(domain={self.domain}, expression={self.rhs})"

    @override
    def gamsRepr(self) -> str:
        """
        Representation of the Smin operation in GAMS language.

        Returns
        -------
        str

        Examples
        --------
        >>> from gamspy import Container, Set, Parameter, Variable, Smin
        >>> m = Container()
        >>> i = Set(m, "i", records=['i1','i2', 'i3'])
        >>> c = Parameter(m, "c", domain=i)
        >>> v = Variable(m, "v", domain=i)
        >>> Smin(i, c[i]*v[i]).gamsRepr()
        'smin(i,c(i) * v(i))'

        """
        repr = super().gamsRepr()
        return repr


class Smax(Operation):
    """
    Represents a smax operation over a domain.

    Parameters
    ----------
    domain : Set | Alias | ImplicitSet | Sequence[Set | Alias], Domain, Condition
    rhs : Operation
            | Expression
            | MathOp
            | ImplicitVariable
            | ImplicitParameter
            | int
            | bool
            | Variable
            | Parameter

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=['i1','i2', 'i3'])
    >>> v = gp.Variable(m, "v")
    >>> e = gp.Equation(m, "e", type="eq")
    >>> p = gp.Parameter(m, "p", domain=[i], records=[("i1", 1), ("i2", 2), ("i3", 4)])
    >>> e[...] = gp.Smax(i, p[i]) <= v

    Condition on several indices with ``Domain``, since a tuple has no ``where``:

    >>> j = gp.Set(m, "j", records=['j1','j2'])
    >>> link = gp.Set(m, "link", domain=[i, j], records=[("i1", "j1"), ("i3", "j2")])
    >>> x = gp.Variable(m, "x", domain=[i, j])
    >>> e[...] = gp.Smax(gp.Domain(i, j).where[link[i, j]], x[i, j]) <= v

    """

    def __init__(
        self, domain: OperationIndexType, expression: OperationRhsType
    ) -> None:
        super().__init__(domain, expression, "smax")

    def __repr__(self) -> str:
        return f"Smax(domain={self.domain}, expression={self.rhs})"

    @override
    def gamsRepr(self) -> str:
        """
        Representation of the Smax operation in GAMS language.

        Returns
        -------
        str

        Examples
        --------
        >>> from gamspy import Container, Set, Parameter, Variable, Smax
        >>> m = Container()
        >>> i = Set(m, "i", records=['i1','i2', 'i3'])
        >>> c = Parameter(m, "c", domain=i)
        >>> v = Variable(m, "v", domain=i)
        >>> Smax(i, c[i]*v[i]).gamsRepr()
        'smax(i,c(i) * v(i))'

        """
        repr = super().gamsRepr()
        return repr


class Sand(Operation):
    """
    Represents a sand operation over a domain.

    Parameters
    ----------
    domain : Set | Alias | ImplicitSet | Sequence[Set | Alias], Domain, Condition
    rhs : Operation
            | Expression
            | MathOp
            | ImplicitVariable
            | ImplicitParameter
            | int
            | bool
            | Variable
            | Parameter

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=['i1','i2', 'i3'])
    >>> p = gp.Parameter(m, domain=i)
    >>> p[i] = gp.math.uniformInt(0,1)
    >>> result = gp.Parameter(m)
    >>> result[:] = gp.Sand(i, p[i])

    """

    def __init__(
        self, domain: OperationIndexType, expression: OperationRhsType
    ) -> None:
        super().__init__(domain, expression, "sand")

    def __repr__(self) -> str:
        return f"Sand(domain={self.domain}, expression={self.rhs})"

    @override
    def gamsRepr(self) -> str:
        """
        Representation of the Sand operation in GAMS language.

        Returns
        -------
        str

        Examples
        --------
        >>> from gamspy import Container, Set, Parameter, Variable, Sor, Sand
        >>> m = Container()
        >>> i = Set(m, "i", records=['i1','i2', 'i3'])
        >>> v = Variable(m, "v", domain=i, type="binary")
        >>> Sand(i, v[i]).gamsRepr()
        'sand(i,v(i))'

        """
        repr = super().gamsRepr()
        return repr


class Sor(Operation):
    """
    Represents a sor operation over a domain.

    Parameters
    ----------
    domain : Set | Alias | ImplicitSet | Sequence[Set | Alias], Domain, Condition
    rhs : Operation
            | Expression
            | MathOp
            | ImplicitVariable
            | ImplicitParameter
            | int
            | bool
            | Variable
            | Parameter

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=['i1','i2', 'i3'])
    >>> p = gp.Parameter(m, domain=i)
    >>> p[i] = gp.math.uniformInt(0,1)
    >>> result = gp.Parameter(m)
    >>> result[:] = gp.Sor(i, p[i])

    """

    def __init__(
        self, domain: OperationIndexType, expression: OperationRhsType
    ) -> None:
        super().__init__(domain, expression, "sor")

    def __repr__(self) -> str:
        return f"Sor(domain={self.domain}, expression={self.rhs})"

    @override
    def gamsRepr(self) -> str:
        """
        Representation of the Sor operation in GAMS language.

        Returns
        -------
        str

        Examples
        --------
        >>> from gamspy import Container, Set, Parameter, Variable, Sor
        >>> m = Container()
        >>> i = Set(m, "i", records=['i1','i2', 'i3'])
        >>> v = Variable(m, "v", domain=i, type="binary")
        >>> Sor(i, v[i]).gamsRepr()
        'sor(i,v(i))'

        """
        repr = super().gamsRepr()
        return repr


class Ord(operable.Operable):
    """
    The operator ord may be used only with one-dimensional sets.

    Parameters
    ----------
    set : Set | Alias

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> t = gp.Set(m, name="t", description="time periods", records=[str(x) for x in range(1985, 1996)])
    >>> val = gp.Parameter(m, name="val", domain=[t])
    >>> val[t] = gp.Ord(t)

    """

    def __new__(cls, symbol: Set | Alias) -> Ord | int:
        if not isinstance(symbol, (syms.Set, syms.Alias)):
            raise ValidationError("Ord operation is only for Set and Alias objects!")

        if symbol.is_singleton:
            return 1

        return super().__new__(cls)

    def __init__(self, symbol: Set | Alias) -> None:
        self._symbol = symbol
        self.container = symbol.container
        self.domain: list[Set | Alias] = []

    @property
    def where(self) -> condition.Condition:
        return condition.Condition(self)

    def __eq__(self, other: OperableType) -> Expression:
        return expression.build_comparison(self, "=e=", other)

    def __ge__(self, other: OperableType) -> Expression:
        return expression.build_comparison(self, "=g=", other)

    def __le__(self, other: OperableType) -> Expression:
        return expression.build_comparison(self, "=l=", other)

    def __ne__(self, other: OperableType) -> Expression:
        return expression.Expression(self, "ne", other)

    def __hash__(self) -> int:
        return id(self)

    def __bool__(self) -> bool:
        raise ValidationError("Ord operation cannot be used as a truth value.")

    def gamsRepr(self) -> str:
        """
        Representation of the Ord operation in GAMS language.

        Returns
        -------
        str

        Examples
        --------
        >>> from gamspy import Container, Set, Ord
        >>> m = Container()
        >>> i = Set(m, "i", records=['i1','i2', 'i3'])
        >>> Ord(i).gamsRepr()
        'ord(i)'

        """
        return f"ord({self._symbol.name})"

    def latexRepr(self) -> str:
        r"""
        Representation of Ord function in Latex.

        Returns
        -------
        str

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> print(gp.Ord(i).latexRepr())
        \operatorname{ord}(i)

        """
        return self._math_repr(LATEX)

    def unicodeRepr(self) -> str:
        """
        Representation of Ord function in mathematical notation with Unicode
        characters.

        Returns
        -------
        str

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> print(gp.Ord(i).unicodeRepr())
        ord(i)

        """
        return self._math_repr(UNICODE)

    def _math_repr(self, notation: Notation) -> str:
        name = self._symbol._math_name(notation)
        return f"{notation.operator_name('ord')}({name})"


class Card(operable.Operable):
    """
    The operator card may be used with any symbol and returns its number of records.

    Parameters
    ----------
    symbol : Set | Alias | Parameter | Variable | Equation

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> t = gp.Set(m, name="t", description="time periods", records=[str(x) for x in range(1985, 1996)])
    >>> s = gp.Parameter(m, name="s")
    >>> s[...] = gp.Card(t)

    """

    def __init__(self, symbol: Set | Alias | Parameter | Variable | Equation) -> None:
        if not isinstance(
            symbol, (syms.Set, syms.Alias, syms.Parameter, syms.Variable, syms.Equation)
        ):
            raise ValidationError(
                "Card operation is only for Set, Alias, Parameter, Variable and Equation objects!"
            )

        self._symbol = symbol
        self.container = symbol.container
        self.domain: list[Set | Alias] = []

    @property
    def where(self) -> condition.Condition:
        return condition.Condition(self)

    def __eq__(self, other: OperableType) -> Expression:
        return expression.build_comparison(self, "=e=", other)

    def __ge__(self, other: OperableType) -> Expression:
        return expression.build_comparison(self, "=g=", other)

    def __le__(self, other: OperableType) -> Expression:
        return expression.build_comparison(self, "=l=", other)

    def __ne__(self, other: OperableType) -> Expression:
        return expression.Expression(self, "ne", other)

    def __hash__(self) -> int:
        return id(self)

    def __bool__(self) -> bool:
        raise ValidationError(
            "Card operation cannot be used as a truth value. Use len(<symbol>.records) instead."
        )

    def gamsRepr(self) -> str:
        """
        Representation of the Card operation in GAMS language.

        Returns
        -------
        str

        Examples
        --------
        >>> from gamspy import Container, Set, Card
        >>> m = Container()
        >>> i = Set(m, "i", records=['i1','i2', 'i3'])
        >>> Card(i).gamsRepr()
        'card(i)'

        """
        return f"card({self._symbol.name})"

    def latexRepr(self) -> str:
        r"""
        Representation of Card function in Latex.

        Returns
        -------
        str

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> print(gp.Card(i).latexRepr())
        \operatorname{card}(i)

        """
        return self._math_repr(LATEX)

    def unicodeRepr(self) -> str:
        """
        Representation of Card function in mathematical notation with Unicode
        characters.

        Returns
        -------
        str

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> print(gp.Card(i).unicodeRepr())
        card(i)

        """
        return self._math_repr(UNICODE)

    def _math_repr(self, notation: Notation) -> str:
        name = self._symbol._math_name(notation)
        return f"{notation.operator_name('card')}({name})"
