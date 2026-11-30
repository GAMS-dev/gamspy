from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from gams.core.gdx import GMS_DT_PAR

import gamspy._algebra.expression as expression
import gamspy._algebra.number as number
import gamspy._algebra.operable as operable
import gamspy._algebra.operation as operation
import gamspy._symbols as syms
import gamspy._symbols.implicits as implicits
import gamspy._validation as validation
import gamspy.math.misc as misc
import gamspy.utils as utils
from gamspy._internals import PARAMETER_ATTRIBUTES, DataSource
from gamspy._records_ingestion import ParameterIngestor
from gamspy._symbols.base import NumericSymbol
from gamspy._symbols.equals import equals_parameter
from gamspy._symbols.generate_records import generate_records_parameter
from gamspy._symbols.pivot import pivot_parameter
from gamspy._symbols.utils import _quote_description, assign, scalar_value
from gamspy.exceptions import ValidationError

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd
    from scipy.sparse import coo_matrix

    from gamspy import Card, Container, Ord
    from gamspy._algebra.condition import Condition
    from gamspy._algebra.expression import Expression
    from gamspy._algebra.number import Number
    from gamspy._algebra.operation import Operation
    from gamspy._algebra.sparse import SparseAssignment
    from gamspy._extrinsic import ExtrinsicFunction
    from gamspy._symbols.implicits import ImplicitParameter, ImplicitSet
    from gamspy._types import (
        DomainType,
        IndexType,
        OperableType,
        ParameterRecordsType,
    )
    from gamspy.math.misc import MathOp


class Parameter(operable.Operable, NumericSymbol):
    """
    Represents a Parameter symbol in GAMS.

    Parameters are used to hold data (scalars, vectors, or multi-dimensional arrays).
    See https://gamspy.readthedocs.io/en/latest/user/basics/parameter.html

    Parameters
    ----------
    container : Container
        The Container object that this parameter belongs to.
    name : str, optional
        Name of the parameter. If not provided, a unique name is generated automatically.
    domain : DomainType, optional
        The domain of the parameter. Can be a list of Sets/Aliases, a single Set/Alias,
        or strings representing set names. Use :data:`UNIVERSE <gamspy.UNIVERSE>` for the universe
        set (the bare string ``"*"`` is also accepted, but discouraged). Default is [] (scalar).
    records : Sequence | np.ndarray | int | float | pd.DataFrame | pd.Series, optional
        Initial values to populate the parameter. Can be a scalar, a list, a numpy array, or a pandas DataFrame.
    domain_forwarding : bool | list[bool], optional
        If True, adding records to this parameter will implicitly add new elements to the
        domain sets (if they are dynamic). Default is False.
    description : str, optional
        A human-readable description of the parameter.
    uels_on_axes : bool, optional
        If True, implies that the Unique Element Labels (UELs) for the domain are
        contained in the axes (index/columns) of the provided `records` object
        (e.g., pandas DataFrame). Default is False.
    is_miro_input : bool, optional
        If True, flags this parameter as an input symbol for GAMS MIRO. Default is False.
    is_miro_output : bool, optional
        If True, flags this parameter as an output symbol for GAMS MIRO. Default is False.
    is_miro_table : bool, optional
        If True, flags this parameter as a table symbol for GAMS MIRO. Default is False.
    drop_domain_violations : bool, optional
        If True, records with labels outside the domain are dropped instead of
        raising :class:`DomainViolationError <gamspy.exceptions.DomainViolationError>`.
        Default is False.

    Examples
    --------
    >>> import gamspy as gp
    >>> m = gp.Container()
    >>> i = gp.Set(m, "i", records=['i1', 'i2'])
    >>> a = gp.Parameter(m, "a", domain=[i], records=[['i1', 1], ['i2', 2]], description="Input data")

    """

    @classmethod
    def _constructor_bypass(
        cls,
        container: Container,
        name: str,
        domain: DomainType | None = None,
        records: pd.DataFrame | None = None,
        description: str = "",
    ) -> Parameter:
        obj = cast("Parameter", object.__new__(cls))
        obj._gams_type = GMS_DT_PAR
        obj._gams_subtype = 0
        obj._init_symbol(
            container,
            name,
            domain,
            records=records,
            description=description,
            validate=False,
        )

        return obj

    def _redefine(
        self,
        container: Container | None = None,
        name: str | None = None,
        domain: DomainType | None = None,
        records: ParameterRecordsType | None = None,
        domain_forwarding: bool | list[bool] = False,
        description: str = "",
        uels_on_axes: bool = False,
        is_miro_input: bool = False,
        is_miro_output: bool = False,
        is_miro_table: bool = False,
        *,
        drop_domain_violations: bool = False,
    ) -> None:
        self._redefine_symbol(
            domain,
            domain_forwarding=domain_forwarding,
            description=description,
            is_miro_input=is_miro_input,
            is_miro_output=is_miro_output,
            is_miro_table=is_miro_table,
        )
        self._redefine_records(
            records,
            uels_on_axes=uels_on_axes,
            drop_domain_violations=drop_domain_violations,
        )

    def __init__(
        self,
        container: Container | None = None,
        name: str | None = None,
        domain: DomainType | None = None,
        records: ParameterRecordsType | None = None,
        domain_forwarding: bool | list[bool] = False,
        description: str = "",
        uels_on_axes: bool = False,
        is_miro_input: bool = False,
        is_miro_output: bool = False,
        is_miro_table: bool = False,
        *,
        drop_domain_violations: bool = False,
    ) -> None:
        container, name = self._resolve_container_and_name(
            container,
            name,
            prefix="p",
            is_miro=is_miro_input or is_miro_output,
        )
        self._gams_type = GMS_DT_PAR
        self._gams_subtype = 0
        self._init_symbol(
            container,
            name,
            domain,
            description=description,
            domain_forwarding=domain_forwarding,
            is_miro_input=is_miro_input,
            is_miro_output=is_miro_output,
            is_miro_table=is_miro_table,
        )
        self._init_records(
            records,
            uels_on_axes=uels_on_axes,
            drop_domain_violations=drop_domain_violations,
        )

    def _init_records(
        self,
        records: ParameterRecordsType | None,
        *,
        uels_on_axes: bool,
        drop_domain_violations: bool,
    ) -> None:
        if records is None:
            super()._init_records(
                records,
                uels_on_axes=uels_on_axes,
                drop_domain_violations=drop_domain_violations,
            )
            return

        with self._miro_unprotected():
            self._setRecords(
                records,
                uels_on_axes=uels_on_axes,
                drop_domain_violations=drop_domain_violations,
            )
            # The records of a scalar are sent to GAMS with its declaration.
            if self.dimension == 0 and not self._is_miro_symbol:
                self._should_unload_to_gams = False
            self._container._synch_with_gams()

    def __getitem__(self, indices: IndexType) -> ImplicitParameter:
        domain = validation.validate_domain(self, indices)

        return implicits.ImplicitParameter(self, name=self.name, domain=domain)

    def __setitem__(
        self,
        indices: IndexType,
        rhs: Operation
        | Expression
        | MathOp
        | Condition
        | Parameter
        | ImplicitSet
        | ImplicitParameter
        | float
        | int
        | Ord
        | Card
        | Number
        | ExtrinsicFunction
        | SparseAssignment,
    ) -> None:
        # self[domain] = rhs
        domain = validation.validate_domain(self, indices)
        assign(
            self,
            implicits.ImplicitParameter(self, name=self.name, domain=domain),
            rhs,
            domain,
        )

    def __eq__(self, other: OperableType) -> Expression:
        op = "eq"
        if isinstance(
            other,
            (
                syms.Variable,
                implicits.ImplicitVariable,
                expression.Expression,
                operation.Operation,
                misc.MathOp,
            ),
        ):
            op = "=e="
        return expression.Expression(self, op, other)

    def __ne__(self, other: OperableType) -> Expression:
        return expression.Expression(self, "ne", other)

    def __repr__(self) -> str:
        return f"Parameter(name='{self.name}', domain={self.domain})"

    @property
    def T(self) -> ImplicitParameter:
        """
        Alias for the `.t()` method.

        Returns
        -------
        ImplicitParameter
        """
        return self.t()

    def t(self) -> ImplicitParameter:
        """
        Returns an ImplicitParameter derived from this
        parameter by swapping its last two indices. This operation
        does not generate a new parameter in GAMS.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=['i1','i2'])
        >>> j = gp.Set(m, "j", records=['j1','j2'])
        >>> v = gp.Parameter(m, "v", domain=[i, j])
        >>> v_t = v.t()
        >>> v_t.domain
        [Set(name='j', domain=['*']), Set(name='i', domain=['*'])]
        >>> v_t[i, j] # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        gamspy.exceptions.ValidationError:
        >>> v_t["j1", "i1"].gamsRepr()
        'v("i1","j1")'

        """
        from gamspy.math.matrix import _transpose

        return _transpose(self, "Parameter")  # ty: ignore[invalid-explicit-return]

    @property
    def _attributes(self) -> list[str]:
        return list(PARAMETER_ATTRIBUTES)

    @property
    def summary(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "domain": self.domain_names,
            "domain_type": self.domain_type,
            "dimension": self.dimension,
            "number_records": self.number_records,
        }

    def toValue(self) -> float:
        """
        Returns the numerical value of a scalar Parameter.

        Returns
        -------
        float | None
            The floating-point value of the scalar parameter.

        Raises
        ------
        TypeError
            If the parameter is not a scalar (dimension > 0).

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> p = gp.Parameter(m, name="p", records=42.5)
        >>> p.toValue()
        np.float64(42.5)

        """
        from gamspy._symbols.utils import toValueParameter

        return toValueParameter(self)

    def toList(self) -> list:
        """
        Converts the records of the Parameter to a Python list.

        Returns
        -------
        list | None
            A list containing the parameter's data. For scalars, it returns a list with a single
            numerical value. For multi-dimensional parameters, it returns a list of tuples where
            the last element of each tuple is the value. Returns an empty list if there are no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> import numpy as np
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["seattle", "san-diego"])
        >>> d = gp.Parameter(m, name="d", domain=[i], records=np.array([10, 25]))
        >>> d.toList()
        [('seattle', 10.0), ('san-diego', 25.0)]

        """
        from gamspy._symbols.utils import toListParameter

        return toListParameter(self)

    def toDict(self, orient: str | None = None) -> dict:
        """
        Converts the records of a non-scalar Parameter to a Python dictionary.

        Parameters
        ----------
        orient : str | None, optional
            The format of the dictionary. Options are:
            - "natural" (default): Maps domain elements to values (e.g., `{'A': 10.0}`).
              For multi-dimensional parameters, keys are tuples (e.g., `{(A, X): 10.0}`).
            - "columns": Returns a dictionary of columns (e.g., `{'i': {0: 'A'}, 'value': {0: 10.0}}`).

        Returns
        -------
        dict
            A dictionary containing the parameter's data. Returns an empty dict if there are no records.

        Raises
        ------
        TypeError
            If the parameter is a scalar.

        Examples
        --------
        >>> import gamspy as gp
        >>> import numpy as np
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["seattle", "san-diego"])
        >>> p = gp.Parameter(m, name="p", domain=[i], records=np.array([10.0, 20.0]))
        >>> p.toDict()
        {'seattle': 10.0, 'san-diego': 20.0}

        """
        from gamspy._symbols.utils import toDictParameter

        return toDictParameter(self, orient=orient)

    def toSparseCoo(self) -> coo_matrix | None:
        """
        Converts the parameter records to a SciPy sparse COOrdinate format (coo_matrix).

        This method is only available for parameters with 2 or fewer dimensions.
        For scalar parameters (0D), it returns a 1x1 matrix. For 1D parameters,
        it returns a 1xN matrix. For 2D parameters, it returns an MxN matrix.

        Returns
        -------
        coo_matrix | None
            A SciPy sparse COO matrix containing the parameter values. Returns None
            if there are no records.

        Raises
        ------
        ValidationError
            If the parameter has a dimension greater than 2.

        Examples
        --------
        >>> import gamspy as gp
        >>> import numpy as np
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> j = gp.Set(m, name="j", records=["X", "Y"])
        >>> p = gp.Parameter(m, name="p", domain=[i, j])
        >>> p.setRecords(np.array([[1, 0], [0, 2]]))
        >>> sparse_mat = p.toSparseCoo()  # doctest: +SKIP

        """
        return self._toSparseCoo(self._default_attribute)

    def toDense(self) -> np.ndarray:
        """
        Convert symbol records to a dense numpy.array format

        Returns
        -------
        ndarray
            A numpy array with symbol records. Array of zeros if the symbol has no records.

        Examples
        --------
        >>> import numpy as np
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> j = gp.Set(m, "j", records=["new-york", "chicago", "topeka"])
        >>> s = gp.Parameter(m, "s", [j], records=np.array([3,4,5]))
        >>> print(s.toDense())
        [3. 4. 5.]

        """
        if self.is_scalar and self.records is not None:
            return np.array(scalar_value(self.records, "value", 0.0), dtype=float)

        return self._toDense("value", 0.0)

    def pivot(
        self,
        index: str | list | None = None,
        columns: str | list | None = None,
        fill_value: int | float | str | None = None,
    ) -> pd.DataFrame:
        """
        Convenience function to pivot records into a new shape (only symbols with >1D can be pivoted).

        Parameters
        ----------
        index : str | list, optional
            If index is None then it is set to dimensions [0..dimension-1], by default None
        columns : str | list, optional
            If columns is None then it is set to the last dimension, by default None
        fill_value : int | float | str, optional
            Missing values in the pivot will take the value provided by fill_value, by default None

        Returns
        -------
        pd.DataFrame
            The pivoted DataFrame representing the parameter records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> j = gp.Set(m, name="j", records=["X", "Y"])
        >>> p = gp.Parameter(m, name="p", domain=[i, j], records=[("A", "X", 10), ("B", "Y", 20)])
        >>> df = p.pivot()

        """
        return pivot_parameter(self, index, columns, fill_value)

    def generateRecords(
        self,
        density: int | float | list | None = None,
        func: Callable | None = None,
        seed: int | None = None,
    ) -> None:
        """
        Generates records with the Cartesian product of all domain sets.

        Parameters
        ----------
        density : int | float | list, optional
            Takes any value on the interval [0,1]. If density is <1 then randomly selected records will be removed.
            `density` will accept a `list` of length `dimension` which allows users to specify a density per symbol dimension,
            by default None.
        func : Callable, optional
            Functions to generate the records, by default None; numpy.random.uniform(0,1)
        seed : int, optional
            Random number state can be set with `seed` argument, by default None

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> p = gp.Parameter(m, name="p", domain=[i])
        >>> p.generateRecords(seed=42)

        """
        generate_records_parameter(self, density, func, seed)

    def equals(
        self,
        other: Parameter,
        check_meta_data: bool = True,
        rtol: int | float | None = None,
        atol: int | float | None = None,
    ) -> bool:
        """
        Used to compare the symbol to another symbol

        Parameters
        ----------
        other : Parameter
            Other Symbol to compare with
        check_uels : bool, optional
            If True, check both used and unused UELs and confirm same order, otherwise only check used UELs in data and do not check UEL order. by default True
        check_meta_data : bool, optional
            If True, check that symbol name and description are the same, otherwise skip. by default True
        rtol : int | float, optional
            relative tolerance, by default None
        atol : int | float, optional
            absolute tolerance, by default None

        Returns
        -------
        bool
            True if symbols are equal, False otherwise

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> p1 = gp.Parameter(m, name="p1", records=10.0001)
        >>> p2 = gp.Parameter(m, name="p2", records=10.0002)
        >>> p1.equals(p2, check_meta_data=False, atol=1e-3)
        True

        """
        return equals_parameter(self, other, check_meta_data, rtol, atol)

    @property
    def records(self) -> pd.DataFrame | None:
        """
        Returns the records (data) of the Parameter as a DataFrame.

        Returns
        -------
        pd.DataFrame | None
            The dataframe containing the parameter's data.

        Examples
        --------
        >>> import gamspy as gp
        >>> import numpy as np
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["seattle", "san-diego"])
        >>> d = gp.Parameter(m, name="d", domain=[i])
        >>> d.setRecords(np.array([10, 25]))
        >>> d.toList()
        [('seattle', 10.0), ('san-diego', 25.0)]

        """
        return self._get_records()

    @records.setter
    def records(self, records: pd.DataFrame | None) -> None:
        self._assign_records(records)

    def __hash__(self) -> int:
        return id(self)

    def _setRecords(
        self,
        records: ParameterRecordsType,
        *,
        uels_on_axes: bool = False,
        drop_domain_violations: bool = False,
    ) -> None:
        ParameterIngestor(self).ingest(records, uels_on_axes=uels_on_axes)
        self._handle_domain_violations(drop=drop_domain_violations)

    def setRecords(
        self,
        records: ParameterRecordsType | None,
        uels_on_axes: bool = False,
        *,
        drop_domain_violations: bool = False,
    ) -> None:
        """
        Sets the records (data) of the Parameter.

        This is a convenience method to load data into the parameter. It handles various
        input formats like scalars, lists, numpy arrays, and pandas DataFrames.
        If `uels_on_axes=True`, it assumes that all domain information is contained
        in the axes (index/columns) of the pandas object, and the data will be flattened if necessary.

        Parameters
        ----------
        records : Sequence | np.ndarray | int | float | pd.DataFrame | pd.Series
            The data to load. Common formats:


            - Scalar: `10.5`
            - List of tuples/lists: `[['i1', 1], ['i2', 2]]`
            - numpy array: `np.array([1, 2])`
            - pandas DataFrame
        uels_on_axes : bool, optional
            If True, assumes domain elements are in the axes of the DataFrame. Default is False.
        drop_domain_violations : bool, optional
            If True, records with labels outside the domain are dropped instead of
            raising :class:`DomainViolationError <gamspy.exceptions.DomainViolationError>`.
            Default is False.

        Examples
        --------
        >>> import gamspy as gp
        >>> import numpy as np
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i")
        >>> i.setRecords(["seattle", "san-diego"])
        >>> i.toList()
        ['seattle', 'san-diego']

        """
        if (
            isinstance(records, (int, float))
            and self.is_scalar
            and not self._is_frozen_modifiable
        ):
            self._check_miro_protection()
            value = number.Number(float(records)).gamsRepr()
            self._container._add_statement(f"{self.name} = {value};")
            self._container._synch_with_gams()
            self._should_load_from = DataSource.GAMS
            return

        self._update_records(
            records,
            uels_on_axes=uels_on_axes,
            drop_domain_violations=drop_domain_violations,
        )

    def gamsRepr(self) -> str:
        """
        Returns the string representation of this Parameter in the GAMS language.

        The representation includes the parameter name and its domain (e.g., 'p(i, j)').

        Returns
        -------
        str
            The GAMS string representation.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=['i1','i2'])
        >>> d = gp.Parameter(m, "d", domain=i)
        >>> d.gamsRepr()
        'd(i)'

        """
        representation = self.name
        if self.domain:
            representation += self._get_domain_str(self._domain_forwarding)

        return representation

    def getDeclaration(self) -> str:
        """
        Returns the GAMS declaration statement for this Parameter.

        This string is used internally to declare the parameter in the GAMS execution environment.

        Returns
        -------
        str
            The GAMS declaration statement (e.g., 'Parameter p(i);').

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=['i1','i2'])
        >>> a = gp.Parameter(m, "a", [i], records=[['i1',1],['i2',2]])
        >>> a.getDeclaration()
        'Parameter a(i);'

        """
        output = f"Parameter {self.gamsRepr()}"

        if self.description:
            output += " " + _quote_description(self.description)

        if self._records is None:
            output += " / /"

        if self.dimension == 0 and self._records is not None:
            value = scalar_value(self._records, "value", 0.0)
            value = utils._map_special_values(value)
            if isinstance(value, float) and np.isnan(value):
                value = "Undf"

            output += f" / {value} /"

        output += ";"

        return output

    def getAssignment(self) -> str:
        """
        Returns the latest GAMS assignment statement for this Parameter.

        This string represents the last assignment operation performed on the parameter
        (e.g., 'p(i) = 5;').

        Returns
        -------
        str
            The GAMS assignment statement.

        Raises
        ------
        ValidationError
            If the parameter has not been assigned yet.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=['i1','i2'])
        >>> a = gp.Parameter(m, "a", [i], records=[['i1',1],['i2',2]])
        >>> a[i] = a[i] * 5
        >>> a.getAssignment()
        'a(i) = a(i) * 5;'

        """
        if self._assignment is None:
            raise ValidationError("Parameter was not assigned!")

        return self._assignment.getDeclaration()
