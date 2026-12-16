from __future__ import annotations

import contextlib
import itertools
import os
import threading
import warnings
import weakref
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar, cast

import numpy as np
import pandas as pd

import gamspy as gp
import gamspy._algebra.condition as condition
import gamspy.utils as utils
from gamspy._algorithms import generate_unique_labels
from gamspy._categoricals import (
    MISSING,
    assemble_categorical,
    codes_and_categories,
    remove_categories,
    remove_unused_categories,
    set_categories,
    union_categories,
    used_categories,
)
from gamspy._internals import (
    GAMS_MAX_INDEX_DIM,
    VAR_EQU_ATTRIBUTES,
    DataSource,
    DomainStatus,
)
from gamspy._notation import LATEX, UNICODE
from gamspy._records_ingestion import VarEquIngestor
from gamspy._special_values import SpecialValues
from gamspy._symbols.equals import equals_variable
from gamspy._symbols.generate_records import generate_records_variable
from gamspy._symbols.pivot import pivot_variable
from gamspy._universe import UNIVERSE, Universe, is_universe
from gamspy.exceptions import GamspyException, ValidationError

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence

    import graphviz
    from scipy.sparse import coo_matrix

    from gamspy import (
        Alias,
        Container,
        Equation,
        Parameter,
        Product,
        Sand,
        Set,
        Smax,
        Smin,
        Sor,
        Sum,
        UniverseAlias,
        Variable,
    )
    from gamspy._algebra.expression import Expression
    from gamspy._frozen_model import FrozenModel
    from gamspy._notation import Notation
    from gamspy._symbols.implicits import ImplicitParameter
    from gamspy._types import (
        DomainType,
        NormalizedDomainType,
        RecordsSourceType,
        SymbolType,
        VarEquRecordsType,
    )


_declaration_counter = itertools.count()


@dataclass(frozen=True, slots=True)
class DomainViolation:
    symbol: DataSymbol
    dimension: int
    domain: gp.Set | gp.Alias | gp.UniverseAlias
    violations: Any


T = TypeVar("T")


def _deserialize_assignment(declaration: str) -> Expression:
    import gamspy._algebra.expression as expression

    left, operator, right = expression.split_assignment(declaration)
    return expression.Expression(left, operator, right.removesuffix(";"))


class SymbolConstructor(type):
    """Resolves Symbol(container, name) to an already-declared symbol."""

    def __call__(cls: type[T], *args: Any, **kwargs: Any) -> T:  # noqa: ANN401
        container = args[0] if args else kwargs.get("container")
        name = args[1] if len(args) > 1 else kwargs.get("name")

        if container is not None and not isinstance(container, gp.Container):
            raise TypeError(
                f"Container must be of type `Container` but found {type(container)}"
            )

        if name is not None:
            if not isinstance(name, str):
                raise TypeError(f"Name must be of type `str` but found {type(name)}")

            if container is None:
                container = gp._ctx_managers.get(
                    (os.getpid(), threading.get_native_id())
                )

            existing = None if container is None else container._data.get(name)
            if existing is not None:
                clash = (
                    f"Cannot create {cls.__name__} `{name}`: the container"
                    f" already has {type(existing).__name__} `{existing.name}`."
                )
                if existing.name != name:
                    raise ValidationError(
                        f"{clash} symbol names are case-insensitive."
                        " Use a different name."
                    )

                if not isinstance(existing, cls):
                    raise TypeError(clash)

                existing._redefine(*args, **kwargs)
                return existing

        return type.__call__(cls, *args, **kwargs)


class BaseSymbol(metaclass=SymbolConstructor):
    is_universe: bool = False
    name: str
    records: pd.DataFrame | None
    _container: Container

    @staticmethod
    def _container_proxy(container: Container) -> Container:
        if isinstance(container, weakref.ProxyType):
            return container

        return cast("Container", weakref.proxy(container))

    def _resolve_container_and_name(
        self,
        container: Container | None,
        name: str | None,
        *,
        prefix: str,
        is_miro: bool = False,
    ) -> tuple[Container, str]:
        import gamspy._validation as validation

        if is_miro and name is None:
            raise ValidationError("Please specify a name for miro symbols.")

        if container is None:
            try:
                container = gp._ctx_managers[(os.getpid(), threading.get_native_id())]
            except KeyError as e:
                raise ValidationError(
                    f"{type(self).__name__} requires a container."
                ) from e

        if name is None:
            return container, container._get_symbol_name(prefix=prefix)

        name = validation.validate_name(name)
        return container, name.lower() if is_miro else name

    @property
    def where(self: SymbolType) -> condition.Condition:
        return condition.Condition(self)

    def __bool__(self) -> bool:
        raise ValidationError("A symbol cannot be used as a truth value.")

    def __len__(self) -> int:
        if self.records is not None:
            return len(self.records.index)

        return 0

    def latexRepr(self) -> str:
        """
        Representation of symbol in Latex.

        Returns
        -------
        str

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> print(i.latexRepr())
        i

        """
        return self._math_repr(LATEX)

    def unicodeRepr(self) -> str:
        """
        Representation of symbol in mathematical notation with Unicode characters.

        Returns
        -------
        str

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> print(i.unicodeRepr())
        i

        """
        return self._math_repr(UNICODE)

    def _math_name(self, notation: Notation) -> str:
        return notation.symbol_name(self.name)

    def _math_repr(self, notation: Notation) -> str:
        return self._math_name(notation)

    def toGraph(self) -> graphviz.Digraph:
        """
        Return a ``graphviz.Digraph`` of this symbol's expression tree.

        For an :class:`~gamspy.Equation` this is the ``..`` definition; for a
        :class:`~gamspy.Parameter`/:class:`~gamspy.Variable` (and attribute
        assignments) it is the latest assignment. Requires the optional
        ``graphviz`` dependency (``pip install gamspy[graph]``).

        Returns
        -------
        graphviz.Digraph

        Raises
        ------
        ValidationError
            If the symbol has no assignment or definition to graph.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["i1", "i2"])
        >>> v = gp.Variable(m, "v", domain=[i])
        >>> a = gp.Parameter(m, "a", domain=[i])
        >>> e = gp.Equation(m, "e", domain=[i])
        >>> e[i] = a[i] <= v[i]
        >>> graph = e.toGraph()  # doctest: +SKIP

        """
        import gamspy._algebra.expression as expression

        definition = getattr(self, "_definition", None)
        if definition is not None:
            return expression.create_graph(definition)

        assignment = getattr(self, "_assignment", None)
        if assignment is not None:
            return expression.create_graph(assignment)

        raise ValidationError(
            f"'{self.name}' has no assignment or definition to graph."
        )

    @property
    def synchronize(self) -> bool:
        """
        Synchronization state of the symbol. If True, the symbol data
        will be communicated with GAMS. Otherwise, GAMS state will not be updated.

        Returns
        -------
        bool
        """
        return True

    @synchronize.setter
    def synchronize(self, value: bool) -> None:
        warnings.warn(
            "`symbol.synchronize` has no effect and will be deprecated in a future release.",
            category=DeprecationWarning,
            stacklevel=2,
        )

    def sum(
        self: Set | Alias | Parameter | Variable,
        *indices: Set | Alias,
    ) -> Sum:
        """
        Equivalent to Sum(indices, obj[obj.domain]). For example:

        v = Variable(m, domain=[i, j, k])
        v.sum() is equivalent to Sum((i,j), v[i, j, k])
        v.sum(i) is equivalent to Sum(i, v[i, j, k])
        v.sum(i, j) is equivalent to Sum((i, j), v[i, j, k])

        Returns
        -------
        Sum
            Generated Sum operation.

        Raises
        ------
        ValidationError
            In case the symbol is scalar.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> j = gp.Set(m, "j")
        >>> x = gp.Parameter(m, "x", domain=[i, j])
        >>> y = gp.Parameter(m, "y")
        >>> x.sum().gamsRepr()
        'sum((i,j),x(i,j))'
        >>> gp.Sum((i, j), x[i, j]).gamsRepr()
        'sum((i,j),x(i,j))'

        """
        if not self.domain:
            raise ValidationError("Sum operation is not possible on scalar symbols.")

        op_indices = indices if indices else self.domain

        return gp.Sum(op_indices, self[self.domain])  # ty: ignore[invalid-argument-type] Invalid indices are caught in the constructor of the operation

    def product(
        self: Set | Alias | Parameter | Variable,
        *indices: Set | Alias,
    ) -> Product:
        """
        Equivalent to Product(indices, obj[obj.domain]). For example:

        v = Variable(m, domain=[i, j, k])
        v.product() is equivalent to Product((i,j), v[i, j, k])
        v.product(i) is equivalent to Product(i, v[i, j, k])
        v.product(i, j) is equivalent to Product((i, j), v[i, j, k])

        Returns
        -------
        Product
            Generated Product operation.

        Raises
        ------
        ValidationError
            In case the symbol is scalar.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> j = gp.Set(m, "j")
        >>> x = gp.Parameter(m, "x", domain=[i, j])
        >>> y = gp.Parameter(m, "y")
        >>> x.product().gamsRepr()
        'prod((i,j),x(i,j))'
        >>> gp.Product((i, j), x[i, j]).gamsRepr()
        'prod((i,j),x(i,j))'

        """
        if not self.domain:
            raise ValidationError(
                "Product operation is not possible on scalar symbols."
            )

        op_indices = indices if indices else self.domain

        return gp.Product(op_indices, self[self.domain])  # ty: ignore[invalid-argument-type] Invalid indices are caught in the constructor of the operation

    def smin(
        self: Set | Alias | Parameter | Variable,
        *indices: Set | Alias,
    ) -> Smin:
        """
        Equivalent to Smin(indices, obj[obj.domain]). For example:

        v = Variable(m, domain=[i, j, k])
        v.smin() is equivalent to Smin((i,j), v[i, j, k])
        v.smin(i) is equivalent to Smin(i, v[i, j, k])
        v.smin(i, j) is equivalent to Smin((i, j), v[i, j, k])

        Returns
        -------
        Smin
            Generated Smin operation.

        Raises
        ------
        ValidationError
            In case the symbol is scalar.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> j = gp.Set(m, "j")
        >>> x = gp.Parameter(m, "x", domain=[i, j])
        >>> y = gp.Parameter(m, "y")
        >>> x.smin().gamsRepr()
        'smin((i,j),x(i,j))'
        >>> gp.Smin((i, j), x[i, j]).gamsRepr()
        'smin((i,j),x(i,j))'

        """
        if not self.domain:
            raise ValidationError("Smin operation is not possible on scalar symbols.")

        op_indices = indices if indices else self.domain

        return gp.Smin(op_indices, self[self.domain])  # ty: ignore[invalid-argument-type] Invalid indices are caught in the constructor of the operation

    def smax(
        self: Set | Alias | Parameter | Variable,
        *indices: Set | Alias,
    ) -> Smax:
        """
        Equivalent to Smax(indices, obj[obj.domain]). For example:

        v = Variable(m, domain=[i, j, k])
        v.smax() is equivalent to Smax((i,j), v[i, j, k])
        v.smax(i) is equivalent to Smax(i, v[i, j, k])
        v.smax(i, j) is equivalent to Smax((i, j), v[i, j, k])

        Returns
        -------
        Smax
            Generated Smax operation.

        Raises
        ------
        ValidationError
            In case the symbol is scalar.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> j = gp.Set(m, "j")
        >>> x = gp.Parameter(m, "x", domain=[i, j])
        >>> y = gp.Parameter(m, "y")
        >>> x.smax().gamsRepr()
        'smax((i,j),x(i,j))'
        >>> gp.Smax((i, j), x[i, j]).gamsRepr()
        'smax((i,j),x(i,j))'

        """
        if not self.domain:
            raise ValidationError("Smax operation is not possible on scalar symbols.")

        op_indices = indices if indices else self.domain

        return gp.Smax(op_indices, self[self.domain])  # ty: ignore[invalid-argument-type] Invalid indices are caught in the constructor of the operation

    def sand(
        self: Set | Alias | Parameter | Variable,
        *indices: Set | Alias,
    ) -> Sand:
        """
        Equivalent to Sand(indices, obj[obj.domain]). For example:

        v = Variable(m, domain=[i, j, k])
        v.sand() is equivalent to Sand((i,j), v[i, j, k])
        v.sand(i) is equivalent to Sand(i, v[i, j, k])
        v.sand(i, j) is equivalent to Sand((i, j), v[i, j, k])

        Returns
        -------
        Sand
            Generated Sand operation.

        Raises
        ------
        ValidationError
            In case the symbol is scalar.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> j = gp.Set(m, "j")
        >>> x = gp.Parameter(m, "x", domain=[i, j])
        >>> y = gp.Parameter(m, "y")
        >>> x.sand().gamsRepr()
        'sand((i,j),x(i,j))'
        >>> gp.Sand((i, j), x[i, j]).gamsRepr()
        'sand((i,j),x(i,j))'

        """
        if not self.domain:
            raise ValidationError("Sand operation is not possible on scalar symbols.")

        op_indices = indices if indices else self.domain

        return gp.Sand(op_indices, self[self.domain])  # ty: ignore[invalid-argument-type] Invalid indices are caught in the constructor of the operation

    def sor(
        self: Set | Alias | Parameter | Variable,
        *indices: Set | Alias,
    ) -> Sor:
        """
        Equivalent to Sor(indices, obj[obj.domain]). For example:

        v = Variable(m, domain=[i, j, k])
        v.sor() is equivalent to Sor((i,j), v[i, j, k])
        v.sor(i) is equivalent to Sor(i, v[i, j, k])
        v.sor(i, j) is equivalent to Sor((i, j), v[i, j, k])

        Returns
        -------
        Sor
            Generated Sor operation.

        Raises
        ------
        ValidationError
            In case the symbol is scalar.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i")
        >>> j = gp.Set(m, "j")
        >>> x = gp.Parameter(m, "x", domain=[i, j])
        >>> y = gp.Parameter(m, "y")
        >>> x.sor().gamsRepr()
        'sor((i,j),x(i,j))'
        >>> gp.Sor((i, j), x[i, j]).gamsRepr()
        'sor((i,j),x(i,j))'

        """
        if not self.domain:
            raise ValidationError("Sor operation is not possible on scalar symbols.")

        op_indices = indices if indices else self.domain

        return gp.Sor(op_indices, self[self.domain])  # ty: ignore[invalid-argument-type] Invalid indices are caught in the constructor of the operation

    @property
    def container(self) -> Container:
        """Container of the symbol"""
        return self._container


class DataSymbol(BaseSymbol):
    """Base class for Set, Parameter, Variable, and Equation."""

    _default_domain: ClassVar[Literal["*"] | None] = None

    @property
    def _should_unload_to_gams(self) -> bool:
        return self._unload_to_gams

    @_should_unload_to_gams.setter
    def _should_unload_to_gams(self, value: bool) -> None:
        self._unload_to_gams = value
        if value:
            self._container._unload_candidates[self._declaration_order] = self

    @property
    def _should_load_from(self) -> RecordsSourceType:
        return self._load_from

    @_should_load_from.setter
    def _should_load_from(self, value: RecordsSourceType) -> None:
        self._load_from = value
        if not isinstance(value, DataSource):
            self._container._unload_candidates[self._declaration_order] = self

    @property
    @abstractmethod
    def _attributes(self) -> list[str]: ...

    @abstractmethod
    def _setRecords(
        self,
        records: VarEquRecordsType,
        *,
        uels_on_axes: bool = False,
        drop_domain_violations: bool = False,
    ) -> None: ...

    @abstractmethod
    def setRecords(
        self,
        records: VarEquRecordsType | None,
        uels_on_axes: bool = False,
        *,
        drop_domain_violations: bool = False,
    ) -> None: ...

    def _init_symbol(
        self: Set | Parameter | Variable | Equation,
        container: Container,
        name: str,
        domain: DomainType | None,
        *,
        records: pd.DataFrame | None = None,
        description: str = "",
        domain_forwarding: bool | list[bool] = False,
        is_miro_input: bool = False,
        is_miro_output: bool = False,
        is_miro_table: bool = False,
        validate: bool = True,
    ) -> None:
        import gamspy._validation as validation

        self._container = self._container_proxy(container)
        self._declaration_order = next(_declaration_counter)
        self.name = name
        normalized_domain = self._normalize_domain(
            container, domain, default=self._default_domain
        )
        self._domain = (
            self._validate_domain(normalized_domain) if validate else normalized_domain
        )
        self._domain_forwarding = domain_forwarding
        self._description = description
        self._records = records
        self._metadata: dict[str, Any] = {}
        self._assignment: Expression | None = None
        self._drop_domain_violations = False
        # Records before setRecords. Restore them if GAMS rejects the new ones.
        self._previous_records: (
            tuple[pd.DataFrame | None, DataSource | FrozenModel] | None
        ) = None
        self._should_load_from = DataSource.NONE
        self._should_unload_to_gams = False
        self._set_miro_flags(
            is_miro_input=is_miro_input,
            is_miro_output=is_miro_output,
            is_miro_table=is_miro_table,
        )
        self._container._data.update({name: self})

        if is_miro_input:
            self._already_loaded = False
            self._container._miro_input_symbols.append(name)

        if is_miro_output:
            self._container._miro_output_symbols.append(name)

        if validate:
            validation.validate_container(self, self._domain)

        self._container._add_statement(self)

    def _set_miro_flags(
        self, *, is_miro_input: bool, is_miro_output: bool, is_miro_table: bool
    ) -> None:
        self._is_miro_input = is_miro_input
        self._is_miro_output = is_miro_output
        self._is_miro_table = is_miro_table
        self._is_miro_symbol = is_miro_input or is_miro_output or is_miro_table

    def _init_records(
        self,
        records: VarEquRecordsType | None,
        *,
        uels_on_axes: bool,
        drop_domain_violations: bool,
    ) -> None:
        with self._miro_unprotected():
            if records is not None:
                self.setRecords(
                    records,
                    uels_on_axes=uels_on_axes,
                    drop_domain_violations=drop_domain_violations,
                )
            elif self._is_miro_symbol:
                # miro symbols must sync at declaration so their records are
                # loaded from the miro gdx.
                self._handle_domain_violations(drop=drop_domain_violations)
                self._should_unload_to_gams = True
                self._container._synch_with_gams()

    def _redefine_symbol(
        self,
        domain: DomainType | None,
        *,
        domain_forwarding: bool | list[bool],
        description: str,
        is_miro_input: bool = False,
        is_miro_output: bool = False,
        is_miro_table: bool = False,
    ) -> None:
        domain = self._normalize_domain(
            self._container, domain, default=self._default_domain
        )
        if any(d1 != d2 for d1, d2 in itertools.zip_longest(self._domain, domain)):
            raise ValueError(
                "Cannot overwrite symbol in container unless symbol domains are equal"
            )

        if self._domain_forwarding != domain_forwarding:
            raise ValueError(
                "Cannot overwrite symbol in container unless"
                " 'domain_forwarding' is left unchanged"
            )

        self._metadata = {}
        self._set_miro_flags(
            is_miro_input=is_miro_input,
            is_miro_output=is_miro_output,
            is_miro_table=is_miro_table,
        )
        self._drop_domain_violations = False

        if description != "":
            self._description = description

    def _redefine_records(
        self,
        records: VarEquRecordsType | None,
        *,
        uels_on_axes: bool,
        drop_domain_violations: bool,
    ) -> None:
        with self._miro_unprotected():
            if records is not None:
                self.setRecords(
                    records,
                    uels_on_axes=uels_on_axes,
                    drop_domain_violations=drop_domain_violations,
                )

    def _serialize(self) -> dict:
        info: dict[str, Any] = {
            "_domain_forwarding": self._domain_forwarding,
            "_is_miro_input": self._is_miro_input,
            "_is_miro_output": self._is_miro_output,
            "_is_miro_table": self._is_miro_table,
            "_metadata": self._metadata,
        }
        if self._assignment is not None:
            info["_assignment"] = self._assignment.getDeclaration()

        return info

    def _deserialize(self, info: dict) -> None:
        for key, value in info.items():
            setattr(self, key, self._deserialize_value(key, value))

        self._is_miro_symbol = (
            self._is_miro_input or self._is_miro_output or self._is_miro_table
        )

        # Relink domain symbols
        new_domain: list = []
        for elem in self._domain:
            if is_universe(elem):
                new_domain.append(UNIVERSE)
            elif isinstance(elem, str):
                new_domain.append(elem)
            else:
                new_domain.append(self._container[elem.name])

        self._domain = new_domain

    def _deserialize_value(self, key: str, value: object) -> object:
        """Rebuilds the value of a serialized attribute."""
        if key == "_assignment":
            return _deserialize_assignment(cast("str", value))

        return value

    def _check_miro_protection(self) -> None:
        if (
            getattr(self, "_is_miro_input", False)
            and self._container._options.miro_protect
        ):
            raise ValidationError(
                f"Cannot assign to protected miro input symbol {self.name}. `miro_protect`"
                " attribute of the container can be set to False to allow"
                " assigning to MIRO input symbols"
            )

    def _get_records(
        self,
    ) -> pd.DataFrame | None:
        if self._should_load_from is not DataSource.NONE:
            self._load_records()

        return self._records

    def _assign_records(self, records: pd.DataFrame | None) -> None:
        self._check_miro_protection()

        if records is not None and not isinstance(records, pd.DataFrame):
            raise TypeError("Symbol 'records' must be type DataFrame")

        self._records = records
        self._drop_domain_violations = False
        self._should_unload_to_gams = True
        self._should_load_from = DataSource.NONE
        self._handle_domain_forwarding()

    def _update_records(
        self,
        records: VarEquRecordsType | None,
        *,
        uels_on_axes: bool,
        drop_domain_violations: bool,
    ) -> None:
        self._check_miro_protection()

        if records is None:
            self._container._add_statement(f"option clear={self.name};")
            self._records = None
            return

        self._remember_records()
        self._setRecords(
            records,
            uels_on_axes=uels_on_axes,
            drop_domain_violations=drop_domain_violations,
        )
        if self._is_frozen_modifiable:
            # Frozen modifiables bypass GAMS, so $load cannot filter the records.
            if self._drop_domain_violations:
                violations = self.findDomainViolations()
                if violations is not None and not violations.empty:
                    self._records = self._records.drop(  # ty: ignore[missing-union-attribute]
                        index=violations.index
                    ).reset_index(drop=True)
            return

        self._container._synch_with_gams()

    def _remember_records(self) -> None:
        if self._previous_records is None and not self._is_frozen_modifiable:
            self._previous_records = (self._records, self._should_load_from)

    def _restore_records(self) -> bool:
        if self._previous_records is None:
            return False

        records, source = self._previous_records
        self._previous_records = None
        if source is DataSource.GAMS:
            return False

        self._records = records
        self._should_load_from = source
        self._should_unload_to_gams = source is DataSource.NONE
        return True

    @contextlib.contextmanager
    def _miro_unprotected(self) -> Generator[None]:
        options = self._container._options
        previous_state = options.miro_protect
        options.miro_protect = False
        try:
            yield
        finally:
            options.miro_protect = previous_state

    def _load_records(self) -> None:
        source = self._should_load_from
        if source is not DataSource.GAMS:
            self._should_load_from = DataSource.NONE
            try:
                cast("FrozenModel", source)._read_records(self)
            except BaseException:
                # The records are still stale, so they are loaded on the next access.
                self._should_load_from = source
                raise

            return

        if self._container._in_loop:
            raise ValidationError(
                "Cannot load symbol records while a loop context manager (e.g. with gp.For, gp.While, gp.Loop, gp.If) is active."
            )

        from gamspy._gdx import get_records

        self._should_load_from = DataSource.NONE
        container = self._container
        gdx_out_name = "_" + utils._get_unique_name() + ".gdx"
        gdx_out_path = os.path.join(container.working_directory, gdx_out_name)
        container._add_statement(f"execute_unload '{gdx_out_path}' , {self.name};")
        try:
            container._synch_with_gams()
            records = get_records(container, gdx_out_path, symbols=[self.name])
        except BaseException:
            # The records are still stale, so they are loaded on the next access.
            self._should_load_from = source
            raise

        self._records = records[self.name]

    @property
    def _is_frozen_modifiable(self) -> bool:
        """Whether a frozen model may modify this symbol."""
        return self.name in self._container._frozen_modifiables

    def _handle_domain_violations(self, *, drop: bool) -> None:
        self._drop_domain_violations = drop or bool(
            gp.get_option("DROP_DOMAIN_VIOLATIONS")
        )

    def _handle_domain_forwarding(self) -> None:
        if self._domain_forwarding:
            if isinstance(self._domain_forwarding, bool):
                forwardings = [self._domain_forwarding] * self.dimension
            else:
                forwardings = self._domain_forwarding

            for elem, forwarding in zip(self.domain, forwardings, strict=True):
                if forwarding and isinstance(elem, (gp.Set, gp.Alias)):
                    elem._should_load_from = DataSource.GAMS

    def _get_domain_str(self, forwardings: bool | list[bool]) -> str:
        import gamspy._symbols.implicits as implicits

        if isinstance(forwardings, bool):
            forwardings = [forwardings] * self.dimension

        set_strs = []
        for elem, forwarding in zip(self.domain, forwardings, strict=False):
            if isinstance(elem, (gp.Set, gp.Alias, implicits.ImplicitSet)):
                elem_str = elem.gamsRepr()
                if forwarding:
                    elem_str += "<"
                set_strs.append(elem_str)
            elif is_universe(elem) or isinstance(elem, str):
                set_strs.append("*")

        return "(" + ",".join(set_strs) + ")"

    @property
    def domain_names(self) -> list[str]:
        """String version of domain names"""
        return [i if isinstance(i, str) else i.name for i in self.domain]

    @property
    def domain_labels(self) -> list[str]:
        """The column headings for the records DataFrame"""
        if self.records is None:
            return []

        return self.records.columns.tolist()[: self.dimension]

    @domain_labels.setter
    def domain_labels(self, labels: list[str] | str) -> None:
        if not isinstance(labels, list):
            labels = [labels]

        if len(labels) != self.dimension:
            raise ValidationError(
                "Attempting to set symbol 'domain_labels', however, len(domain_labels) != symbol dimension."
            )

        # make unique labels if necessary
        labels = generate_unique_labels(labels, reserved=self._attributes)

        # set the domain_labels
        if (
            self.domain_labels is not None
            and self.records is not None
            and self.records.columns.tolist() != labels + self._attributes
        ):
            self.records.columns = labels + self._attributes

    def _normalize_domain(
        self,
        container: Container,
        domain: DomainType | None,
        default: Literal["*"] | None = None,
    ) -> NormalizedDomainType:
        """
        Turn a user given domain into the canonical form. It replaces * elements
        with UNIVERSE sentinel.
        """
        if domain is None:
            return [UNIVERSE] if default == "*" else []

        if isinstance(domain, (gp.Set, gp.Alias, gp.UniverseAlias)):
            return [domain]

        if isinstance(domain, (Universe, str)):
            return [UNIVERSE] if is_universe(domain) else [domain]

        if isinstance(domain, gp.math.Dim):
            return gp.math._generate_dims(container, domain.dims)

        return [UNIVERSE if is_universe(elem) else elem for elem in domain]

    @property
    def domain(
        self,
    ) -> NormalizedDomainType:
        """
        List of domains given either as the UNIVERSE sentinel, a relaxed domain string,
        or as a reference to the Set/Alias object.
        """
        return cast("NormalizedDomainType", self._domain)

    def _validate_domain(self, domain: NormalizedDomainType) -> NormalizedDomainType:
        AnyContainerDomainSymbol = (gp.Set, gp.Alias, gp.UniverseAlias)

        if not all(
            isinstance(i, (AnyContainerDomainSymbol, Universe, str)) for i in domain
        ):
            raise TypeError(
                "All 'domain' elements must be type Set, Alias, UniverseAlias, or str"
            )

        if not all(
            i.dimension == 1 for i in domain if isinstance(i, AnyContainerDomainSymbol)
        ):
            raise ValueError("All linked 'domain' elements must have dimension == 1")

        if len(domain) > GAMS_MAX_INDEX_DIM:
            raise ValueError(f"Symbol 'domain' length cannot be > {GAMS_MAX_INDEX_DIM}")

        return domain

    @property
    def description(self) -> str:
        """Description of the symbol"""
        return self._description

    @property
    def dimension(self) -> int:
        """The dimension of symbol"""
        return len(self.domain)

    @property
    def number_records(self) -> int:
        """Number of records"""
        if self.records is None:
            return 0

        return len(self.records)

    def _getUELCodes(
        self,
        dimension: int,
        *,
        ignore_unused: bool = False,
    ) -> dict[str, int]:
        """Position of every UEL of `dimension` within that dimension."""
        uels = self._getUELs(dimension, ignore_unused=ignore_unused)
        return {uel: code for code, uel in enumerate(uels)}

    def _getUELs(
        self,
        dimensions: int | list[int] | None = None,
        *,
        ignore_unused: bool = False,
    ) -> list[str]:
        """
        Gets UELs from symbol dimensions. If dimensions is None then get UELs from all dimensions (maintains order).
        The argument codes accepts a list of str UELs and will return the corresponding int; must specify a single dimension if passing codes.

        Parameters
        ----------
        dimensions : int | list[int], optional
            Symbols' dimensions, by default None
        ignore_unused : bool, optional
            Flag to ignore unused UELs, by default False

        Returns
        -------
        list[str]
            Only UELs in the data if ignore_unused=True, otherwise return all UELs.
        """
        records = self.records
        if records is None or self.dimension == 0:
            return []

        if not isinstance(dimensions, (list, int, type(None))):
            raise TypeError("Argument 'dimensions' must be type int or NoneType")

        if dimensions is None:
            dimensions = list(range(self.dimension))
        elif isinstance(dimensions, int):
            dimensions = [dimensions]

        if any(not isinstance(dimension, int) for dimension in dimensions):
            raise TypeError("Argument 'dimensions' must only contain type int")

        for dimension in dimensions:
            if dimension >= self.dimension:
                raise ValueError(
                    f"Cannot access symbol 'dimension' `{dimension}`, because `{dimension}` is >= symbol "
                    f"dimension (`{self.dimension}`). (NOTE: symbol 'dimension' is indexed from zero)"
                )

        cats_input = [
            codes_and_categories(records.iloc[:, n].array) for n in dimensions
        ]

        return union_categories(cats_input, ignore_unused=ignore_unused).tolist()

    def _removeUELs(
        self,
        uels: dict | list | str | None = None,
        dimensions: int | Iterable | None = None,
    ) -> None:
        if self.records is None:
            return None

        if dimensions is None:
            dimensions = range(self.dimension)
        elif isinstance(dimensions, int):
            dimensions = [dimensions]

        if any(not isinstance(i, int) for i in dimensions):
            raise TypeError("Argument 'dimensions' must only contain type int")

        for i in dimensions:
            if i >= self.dimension:
                raise ValueError(
                    f"Cannot access symbol 'dimension' `{i}`, because `{i}` is >= symbol "
                    f"dimension (`{self.dimension}`). (NOTE: symbol 'dimension' is indexed from zero)"
                )

        # support bare str category removal
        if isinstance(uels, str):
            uels = [uels]

        if uels is None:
            for n in dimensions:
                try:
                    column = cast("pd.Categorical", self.records.iloc[:, n].array)
                    codes, categories = column.codes, column.categories

                    new_codes, new_categories = remove_unused_categories(
                        codes, categories
                    )
                    if new_codes is codes:  # nothing was unused
                        continue

                    self.records.isetitem(
                        n,
                        assemble_categorical(
                            new_codes,
                            new_categories,
                            ordered=bool(column.ordered),
                            fastpath=True,
                        ),
                    )
                except Exception as err:
                    raise GamspyException(
                        f"Could not remove unused UELs (categories) in symbol "
                        f"dimension `{n}`. Reason: {err}"
                    ) from err
        else:
            try:
                # built once here rather than inside `remove_categories` on every dimension
                removal_set = set(uels)
            except Exception as err:
                raise GamspyException(
                    f"Could not remove unused UELs (categories). Reason: {err}"
                ) from err

            for n in dimensions:
                try:
                    column = self.records.iloc[:, n]
                    intersection = set(column.cat.categories.intersection(removal_set))
                    if not intersection:
                        continue

                    codes, categories = codes_and_categories(column.array)
                    new_codes, new_categories = remove_categories(
                        codes, categories, intersection
                    )
                    self.records.isetitem(
                        n,
                        assemble_categorical(
                            new_codes,
                            new_categories,
                            ordered=column.cat.ordered,
                            fastpath=True,
                        ),
                    )
                except Exception as err:
                    raise GamspyException(
                        f"Could not remove unused UELs (categories) in symbol "
                        f"dimension `{n}`. Reason: {err}"
                    ) from err

    def _getDomainViolations(
        self,
    ) -> list[DomainViolation] | None:
        if self.records is None:
            return None

        AnyContainerDomainSymbol = (gp.Set, gp.Alias, gp.UniverseAlias)

        dvobjs = []
        for n, symobj in enumerate(self.domain):
            if isinstance(symobj, AnyContainerDomainSymbol):
                self_elem = pd.Series(self._getUELs(n, ignore_unused=True))

                # domain violations are generated for all elements if the domain set does not have records
                if symobj.records is not None:
                    domain_elem = pd.Series(symobj._getUELs(ignore_unused=True))
                else:
                    domain_elem = pd.Series([])

                idx = ~self_elem.map(str.casefold).isin(domain_elem.map(str.casefold))

                if any(idx):
                    dvobjs.append(
                        DomainViolation(self, n, symobj, self_elem[idx].tolist())
                    )

        return dvobjs

    def findDomainViolations(self) -> pd.DataFrame | None:
        """
        Records with labels that are not in the domain of the symbol.

        Returns
        -------
        pd.DataFrame | None
            Offending records, or None if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=i, records=[("a", 1), ("b", 2)])
        >>> i.setRecords(["a"])
        >>> p.findDomainViolations()["i"].tolist()
        ['b']

        """
        if self.records is None:
            return None

        violations = self._getDomainViolations()

        if violations:
            for n, v in enumerate(violations):
                set_v = set(v.violations)
                if n == 0:
                    idx = self.records.iloc[:, v.dimension].isin(set_v)
                else:
                    idx = (idx) | (self.records.iloc[:, v.dimension].isin(set_v))

            return self.records.loc[idx, :]

        return self.records.loc[pd.Index([]), :]

    @property
    def domain_type(self) -> str:
        """State of the domain links"""
        return self._domain_status.name

    @property
    def _domain_status(self) -> DomainStatus:
        AnyContainerDomainSymbol = (gp.Set, gp.Alias, gp.UniverseAlias)

        if (
            all(isinstance(i, AnyContainerDomainSymbol) for i in self.domain)
            and self.dimension != 0
        ):
            return DomainStatus.regular
        elif all(is_universe(i) for i in self.domain) or self.dimension == 0:
            return DomainStatus.none

        return DomainStatus.relaxed

    def _assert_valid_records(self) -> None:
        if self.records is None:
            return None

        # make sure and all domains have valid categories
        for i in range(self.dimension):
            if np.any(self.records.iloc[:, i].cat.codes.to_numpy() == -1):
                raise ValidationError(
                    f"Categories are missing from the data in symbol `{self.name}` (dimension {i}) -- "
                    "has resulted in `NaN` domains labels. "
                    "Cannot write symbol until domain labels have been been restored."
                )

    def getSparsity(self) -> float:
        """
        Calculates the sparsity of the symbol's records.

        Sparsity is defined as `1 - (number_of_records / maximum_possible_records)`,
        where the maximum possible records is the product of the number of records
        in each of the symbol's domain sets. A sparsity of 1.0 means the symbol has
        no records (completely empty), while 0.0 means the symbol is fully dense.

        Returns
        -------
        float
            The sparsity of the symbol (between 0.0 and 1.0). Returns `float("nan")` if
            the symbol is a scalar, has a relaxed domain (e.g., `["*"]`), or if any of
            its domain sets have no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> j = gp.Set(m, name="j", records=["X", "Y", "Z"])
        >>> p = gp.Parameter(m, name="p", domain=[i, j], records=[("A", "X", 10)])
        >>> p.getSparsity()
        0.8333333333333334

        """
        if self.domain_type in {"relaxed", "none"}:
            return float("nan")

        domain = cast("list[Set | Alias | UniverseAlias]", self.domain)

        # if there are any domain symbols that do not have records
        if any(not n.number_records for n in domain):
            return float("nan")
        else:
            dense = 1
            for i in [n.number_records for n in domain]:
                dense *= i

            return 1 - self.number_records / dense


_METRIC_REDUCTIONS: dict[str, str] = {
    "max": "max",
    "absmax": "max",
    "min": "min",
    "mean": "mean",
}

_SPECIAL_VALUE_PREDICATES: tuple[Callable[[Any], np.ndarray | np.bool], ...] = (
    SpecialValues.isEps,
    SpecialValues.isNA,
    SpecialValues.isUndef,
    SpecialValues.isPosInf,
    SpecialValues.isNegInf,
)


def _special_value_predicate(value: float) -> Callable[[Any], np.ndarray | np.bool]:
    for predicate in _SPECIAL_VALUE_PREDICATES:
        if predicate(value):
            return predicate

    raise ValidationError("Unknown special value detected")


class NumericSymbol(DataSymbol):
    """Base class for Parameter, Variable, and Equation."""

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Number of UELs that are actually used in every dimension of the symbol.

        Returns
        -------
        tuple[int, ...]
            One entry per dimension. Empty tuple for scalar symbols.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["seattle", "san-diego"])
        >>> d = gp.Parameter(m, "d", domain=[i], records=[("seattle", 1.0)])
        >>> d.shape
        (2,)

        """
        if self.domain_type == "regular":
            domain = cast("Sequence[Set | Alias]", self.domain)
            return tuple(len(entry._getUELs(0, ignore_unused=True)) for entry in domain)

        return tuple(
            len(self._getUELs(dimension, ignore_unused=True))
            for dimension in range(self.dimension)
        )

    @property
    def is_scalar(self) -> bool:
        """
        Returns True if the len(self.domain) = 0

        Returns
        -------
        bool
            True if the len(self.domain) = 0
        """
        return self.dimension == 0

    @property
    def _default_attribute(self) -> str:
        return self._attributes[0]

    def _validate_column(self, column: str | None) -> str:
        if column is None:
            return self._default_attribute

        if not isinstance(column, str):
            raise TypeError(
                f"Argument 'column' must be type str. User passed {type(column)}."
            )

        if column not in self._attributes:
            raise TypeError(
                f"Argument 'column' must be one of the following: {self._attributes}"
            )

        return column

    def _validate_columns(self, columns: str | list[str] | None) -> list[str]:
        """Resolve ``columns`` to a non-empty list of existing attribute columns."""
        if columns is None:
            return [self._default_attribute]

        if not isinstance(columns, (str, list)):
            raise TypeError(
                f"Argument 'columns' must be type str or list. User passed {type(columns)}."
            )

        if isinstance(columns, str):
            columns = [columns]

        if not columns:
            raise ValidationError("Argument 'columns' must not be empty.")

        if any(not isinstance(column, str) for column in columns):
            raise TypeError("Argument 'columns' must contain only type str.")

        attributes = self._attributes
        if any(column not in attributes for column in columns):
            raise TypeError(
                f"Argument 'columns' must be a subset of the following: {attributes}"
            )

        return columns

    def _getDimensionCodes(self, records: pd.DataFrame, dimension: int) -> np.ndarray:
        if self._domain_status is DomainStatus.regular:
            domain = cast("list[Set | Alias]", self.domain)
            domain_records = domain[dimension].records
            assert domain_records is not None
            domain_codes, domain_categories = codes_and_categories(
                domain_records.iloc[:, 0].array
            )
            new_categories = used_categories(domain_codes, domain_categories)

            codes, categories = codes_and_categories(records.iloc[:, dimension].array)
            new_codes, _ = set_categories(codes, categories, new_categories)

            # A label that the domain does not carry has no position to map to.
            if new_codes.size > 0 and new_codes.min() == MISSING:
                labels = records.iloc[:, dimension].to_numpy()[new_codes == MISSING]
                raise ValidationError(
                    f"Symbol `{self.name}` has records whose dimension `{dimension}` "
                    f"labels are not in its domain `{domain[dimension].name}`: "
                    f"{pd.unique(labels).tolist()}. A matrix representation cannot be "
                    "built until the domain violations are resolved."
                )

            return new_codes.astype(int, copy=False)

        return records.iloc[:, dimension].cat.codes.to_numpy(dtype=int)

    def _toDense(self, column: str, default: float) -> np.ndarray:
        if self.records is None:
            return np.full(self.shape, default, dtype=float)

        if self.domain_type == "regular":
            for symobj in cast("list[Set | Alias]", self.domain):
                if symobj.records is None:
                    raise ValidationError(
                        f"The domain element `{symobj.name}` of `{self.name}` has no records. The domain symbols need to have records to get the dense representation."
                    )

                data_cats = symobj.records.iloc[:, 0].unique().tolist()
                cats = symobj.records.iloc[:, 0].cat.categories.tolist()

                if data_cats != cats[: len(data_cats)]:
                    raise ValidationError(
                        f"`toDense` requires that UEL data order of domain set `{symobj.name}` must be "
                        "equal be equal to UEL category order (i.e., the order that set elements "
                        "appear in rows of the dataframe and the order set elements are specified by the categorical). "
                    )
        else:
            for n in range(self.dimension):
                if (self.records.iloc[:, n].cat.codes.to_numpy() == -1).any():
                    raise ValidationError(
                        f"Invalid category detected in dimension `{n}` (code == -1), "
                        "cannot create array until all categories are properly resolved"
                    )

                data_cats = self.records.iloc[:, n].unique().tolist()
                cats = self.records.iloc[:, n].cat.categories.tolist()

                if data_cats != cats[: len(data_cats)]:
                    raise ValidationError(
                        "`toDense` requires (for 'relaxed' symbols) that UEL data order must be "
                        "equal be equal to UEL category order (i.e., the order that set elements "
                        "appear in rows of the dataframe and the order set elements are specified by the categorical). "
                    )

        idx = [
            self._getDimensionCodes(self.records, dimension)
            for dimension in range(self.dimension)
        ]

        a = np.full(self.shape, default, dtype=float)
        a[tuple(idx)] = self.records.loc[:, column].to_numpy(dtype=float)

        return a

    def _getCooIndices(
        self, records: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
        """Row and column position of every record, together with the matrix shape."""
        if self.is_scalar:
            origin = np.zeros(1, dtype=int)
            return origin, origin, (1, 1)

        if self.dimension == 1:
            # A one dimensional symbol becomes a single row matrix.
            columns = self._getDimensionCodes(records, 0)
            (n,) = self.shape
            return np.zeros(len(columns), dtype=int), columns, (1, n)

        rows = self._getDimensionCodes(records, 0)
        columns = self._getDimensionCodes(records, 1)
        m, n = self.shape
        return rows, columns, (m, n)

    def _toSparseCoo(self, column: str) -> coo_matrix | None:
        from scipy.sparse import coo_matrix

        records = self.records
        if records is None:
            return None

        if self.dimension > 2:
            raise ValidationError(
                "Sparse coo_matrix formats are only "
                "available for data that has dimension <= 2"
            )

        rows, columns, shape = self._getCooIndices(records)

        return coo_matrix(
            (records.loc[:, column].to_numpy(dtype=float), (rows, columns)),
            shape=shape,
            dtype=float,
        )

    def findEps(self, column: str | None = None) -> pd.DataFrame | None:
        """
        Records whose ``column`` holds the GAMS special value EPS.

        Parameters
        ----------
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        pd.DataFrame | None
            Matching records, or None if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.EPS), ("b", 1.0)])
        >>> p.findEps()["i"].tolist()
        ['a']

        """
        return self.findSpecialValues(SpecialValues.EPS, column=column)

    def findNA(self, column: str | None = None) -> pd.DataFrame | None:
        """
        Records whose ``column`` holds the GAMS special value NA.

        Parameters
        ----------
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        pd.DataFrame | None
            Matching records, or None if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.NA), ("b", 1.0)])
        >>> p.findNA()["i"].tolist()
        ['a']

        """
        return self.findSpecialValues(SpecialValues.NA, column=column)

    def findUndef(self, column: str | None = None) -> pd.DataFrame | None:
        """
        Records whose ``column`` holds the GAMS special value UNDEF.

        Parameters
        ----------
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        pd.DataFrame | None
            Matching records, or None if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.UNDEF), ("b", 1.0)])
        >>> p.findUndef()["i"].tolist()
        ['a']

        """
        return self.findSpecialValues(SpecialValues.UNDEF, column=column)

    def findPosInf(self, column: str | None = None) -> pd.DataFrame | None:
        """
        Records whose ``column`` holds positive infinity.

        Parameters
        ----------
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        pd.DataFrame | None
            Matching records, or None if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.POSINF), ("b", 1.0)])
        >>> p.findPosInf()["i"].tolist()
        ['a']

        """
        return self.findSpecialValues(SpecialValues.POSINF, column=column)

    def findNegInf(self, column: str | None = None) -> pd.DataFrame | None:
        """
        Records whose ``column`` holds negative infinity.

        Parameters
        ----------
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        pd.DataFrame | None
            Matching records, or None if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.NEGINF), ("b", 1.0)])
        >>> p.findNegInf()["i"].tolist()
        ['a']

        """
        return self.findSpecialValues(SpecialValues.NEGINF, column=column)

    def findSpecialValues(
        self,
        values: float | Sequence[float],
        column: str | None = None,
    ) -> pd.DataFrame | None:
        """
        Records whose ``column`` holds any of the given GAMS special values.

        Parameters
        ----------
        values : float | Sequence[float]
            One or more GAMS special values (see :class:`gamspy.SpecialValues`).
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        pd.DataFrame | None
            Matching records, or None if the symbol has no records. An empty
            ``values`` sequence matches nothing.

        Raises
        ------
        TypeError
            If ``values`` or ``column`` has an unsupported type, or if ``column``
            is not an attribute of this symbol.
        ValidationError
            If any entry of ``values`` is not a GAMS special value.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b", "c"])
        >>> p = gp.Parameter(
        ...     m,
        ...     "p",
        ...     domain=[i],
        ...     records=[("a", gp.SpecialValues.NA), ("b", 1.0), ("c", gp.SpecialValues.EPS)],
        ... )
        >>> p.findSpecialValues([gp.SpecialValues.NA, gp.SpecialValues.EPS])["i"].tolist()
        ['a', 'c']

        """
        column = self._validate_column(column)

        if isinstance(values, bool) or not isinstance(
            values, (int, float, list, tuple)
        ):
            raise TypeError(
                "Argument 'values' must be type float or a sequence of floats. "
                f"User passed {type(values)}."
            )

        if isinstance(values, (int, float)):
            values = [values]

        predicates = [_special_value_predicate(value) for value in values]

        records = self.records
        if records is None:
            return None

        # Convert once: every predicate re-converts whatever it is handed, and a
        # float64 column can be handed over without a copy.
        column_values = records[column].to_numpy(dtype=np.float64, copy=False)
        mask = np.zeros(len(column_values), dtype=bool)
        for predicate in predicates:
            mask |= predicate(column_values)

        return records.loc[mask]

    def countNA(self, columns: str | list[str] | None = None) -> int:
        """
        Number of GAMS NA values across ``columns``.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        int
            The count. Zero if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.NA), ("b", 1.0)])
        >>> p.countNA()
        1

        """
        return self._countSpecialValues(SpecialValues.NA, columns=columns)

    def countEps(self, columns: str | list[str] | None = None) -> int:
        """
        Number of GAMS EPS values across ``columns``.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        int
            The count. Zero if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.EPS), ("b", 1.0)])
        >>> p.countEps()
        1

        """
        return self._countSpecialValues(SpecialValues.EPS, columns=columns)

    def countUndef(self, columns: str | list[str] | None = None) -> int:
        """
        Number of GAMS UNDEF values across ``columns``.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        int
            The count. Zero if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.UNDEF), ("b", 1.0)])
        >>> p.countUndef()
        1

        """
        return self._countSpecialValues(SpecialValues.UNDEF, columns=columns)

    def countPosInf(self, columns: str | list[str] | None = None) -> int:
        """
        Number of positive infinities across ``columns``.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        int
            The count. Zero if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.POSINF), ("b", 1.0)])
        >>> p.countPosInf()
        1

        """
        return self._countSpecialValues(SpecialValues.POSINF, columns=columns)

    def countNegInf(self, columns: str | list[str] | None = None) -> int:
        """
        Number of negative infinities across ``columns``.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        int
            The count. Zero if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", gp.SpecialValues.NEGINF), ("b", 1.0)])
        >>> p.countNegInf()
        1

        """
        return self._countSpecialValues(SpecialValues.NEGINF, columns=columns)

    def _countSpecialValues(
        self,
        special_value: float,
        columns: str | list[str] | None,
    ) -> int:
        validated = self._validate_columns(columns)
        predicate = _special_value_predicate(special_value)

        records = self.records
        if records is None:
            return 0

        # Counting column by column keeps every pass on a contiguous float64
        # array; selecting a sub-frame would materialize a copy first.
        return sum(
            int(
                np.count_nonzero(
                    predicate(records[column].to_numpy(dtype=np.float64, copy=False))
                )
            )
            for column in validated
        )

    def whereMax(self, column: str | None = None) -> list[str] | None:
        """
        Domain of the record holding the largest value of ``column``.

        Parameters
        ----------
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        list[str] | None
            The domain labels of the first maximal record, or None if the symbol
            is scalar, has no records, or holds nothing but NA values.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", 5.0), ("b", 1.0)])
        >>> p.whereMax()
        ['a']

        """
        return self._whereMetric("max", column=column)

    def whereMaxAbs(self, column: str | None = None) -> list[str] | None:
        """
        Domain of the record holding the largest magnitude of ``column``.

        Parameters
        ----------
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        list[str] | None
            The domain labels of the first record with maximal absolute value, or
            None if the symbol is scalar, has no records, or holds nothing but NA
            values.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", -7.0), ("b", 1.0)])
        >>> p.whereMaxAbs()
        ['a']

        """
        return self._whereMetric("absmax", column=column)

    def whereMin(self, column: str | None = None) -> list[str] | None:
        """
        Domain of the record holding the smallest value of ``column``.

        Parameters
        ----------
        column : str | None, optional
            Attribute column to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        list[str] | None
            The domain labels of the first minimal record, or None if the symbol
            is scalar, has no records, or holds nothing but NA values.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", 5.0), ("b", 1.0)])
        >>> p.whereMin()
        ['b']

        """
        return self._whereMetric("min", column=column)

    def _whereMetric(
        self,
        metric: Literal["max", "min", "absmax"],
        column: str | None,
    ) -> list[str] | None:
        validated = self._validate_column(column)

        records = self.records
        dimension = self.dimension
        if records is None or dimension == 0:
            return None

        values = records[validated].to_numpy(dtype=np.float64, copy=False)
        if metric == "absmax":
            values = np.abs(values)

        try:
            position = int(
                np.nanargmin(values) if metric == "min" else np.nanargmax(values)
            )
        except ValueError:
            # No records at all, or a column that holds nothing but NA values.
            return None

        # Reading the domain cell by cell avoids building the mixed dtype Series
        # that `records.iloc[position, :dimension]` would need first.
        return [records.iat[position, dim] for dim in range(dimension)]

    def getMaxValue(self, columns: str | list[str] | None = None) -> float | None:
        """
        Largest value found in ``columns``.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        float | None
            The maximum, NaN if every inspected value is NA, or None if the symbol
            has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", -5.0), ("b", 3.0)])
        >>> p.getMaxValue()
        3.0

        """
        return self._getMetric("max", columns=columns)

    def getMinValue(self, columns: str | list[str] | None = None) -> float | None:
        """
        Smallest value found in ``columns``.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        float | None
            The minimum, NaN if every inspected value is NA, or None if the symbol
            has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", -5.0), ("b", 3.0)])
        >>> p.getMinValue()
        -5.0

        """
        return self._getMetric("min", columns=columns)

    def getMeanValue(self, columns: str | list[str] | None = None) -> float | None:
        """
        Mean of the values found in ``columns``.

        With more than one column this is the mean of the per-column means, which
        differs from the mean over all values whenever the columns do not hold the
        same number of NA values.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        float | None
            The mean, NaN if the values span both infinities or are all NA, or
            None if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", -5.0), ("b", 3.0)])
        >>> p.getMeanValue()
        -1.0

        """
        return self._getMetric("mean", columns=columns)

    def getMaxAbsValue(self, columns: str | list[str] | None = None) -> float | None:
        """
        Largest magnitude found in ``columns``.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            Attribute column(s) to inspect. Defaults to ``value`` for a Parameter
            and ``level`` for a Variable or an Equation.

        Returns
        -------
        float | None
            The maximum absolute value, NaN if every inspected value is NA, or
            None if the symbol has no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, "i", records=["a", "b"])
        >>> p = gp.Parameter(m, "p", domain=[i], records=[("a", -5.0), ("b", 3.0)])
        >>> p.getMaxAbsValue()
        5.0

        """
        return self._getMetric("absmax", columns=columns)

    def _getMetric(
        self,
        metric: Literal["max", "min", "mean", "absmax"],
        columns: str | list[str] | None,
    ) -> float | None:
        validated = self._validate_columns(columns)

        records = self.records
        if records is None:
            return None

        # Reducing a Series is markedly cheaper than reducing a one column frame,
        # and a single attribute is by far the most common request.
        values: pd.Series | pd.DataFrame = (
            records[validated[0]] if len(validated) == 1 else records[validated]
        )

        if metric == "absmax":
            values = values.abs()

        reduction = _METRIC_REDUCTIONS[metric]
        # A column that spans both infinities reduces to NaN and numpy warns on
        # the way there; the result is intended, the warning is not.
        with np.errstate(invalid="ignore"):
            result = getattr(values, reduction)()
            if isinstance(result, pd.Series):
                result = getattr(result, reduction)()

        return float("nan") if pd.isna(result) else float(result)


class VarEquSymbol(NumericSymbol):
    """Base class for Variable and Equation."""

    _attribute_cache: dict[str, ImplicitParameter]

    @property
    @abstractmethod
    def _default_records(self) -> dict[str, float]: ...

    @property
    @abstractmethod
    def type(self) -> str: ...

    def _create_attr(self: Variable | Equation, attr_name: str) -> ImplicitParameter:
        import gamspy._symbols.implicits as implicits

        return implicits.ImplicitParameter(
            self,
            name=f"{self.name}.{attr_name}",
            domain=self.domain,
        )

    def _init_attributes(self) -> None:
        self._attribute_cache = {}

    def _attribute(self: Variable | Equation, suffix: str) -> ImplicitParameter:
        attr = self._attribute_cache.get(suffix)
        if attr is None:
            attr = self._create_attr(suffix)
            self._attribute_cache[suffix] = attr

        return attr

    def _update_attr_domains(self) -> None:
        parent = cast("Variable | Equation", self)
        for suffix, attr in self._attribute_cache.items():
            attr.__init__(parent, name=f"{self.name}.{suffix}", domain=self.domain)

    def _deserialize(self, info: dict) -> None:
        super()._deserialize(info)

        # Refresh the domains of the attributes
        self._update_attr_domains()

    @property
    def _attributes(self) -> list[str]:
        return list(VAR_EQU_ATTRIBUTES)

    @property
    def summary(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "type": self.type,
            "domain": self.domain_names,
            "domain_type": self.domain_type,
            "dimension": self.dimension,
            "number_records": self.number_records,
        }

    def dropDefaults(self) -> None:
        """
        Drops records from the symbol that are equal to their default values.

        This method removes records where all attributes (level, marginal, lower,
        upper, scale) match the default records for the symbol type.
        """
        if self.records is None:
            return None

        mask = np.all(
            self.records[self._attributes]
            == np.array(list(self._default_records.values())),
            axis=1,
        ) & ~np.any(
            (self.records[self._attributes] == 0.0)
            & SpecialValues.isEps(self.records[self._attributes]),
            axis=1,
        )
        self.records = self.records[~mask].reset_index(drop=True)

    def dropNA(self) -> None:
        """
        Drops records from the symbol that contain NA (Not Available) values.

        This method removes any record where at least one of its attributes
        (level, marginal, lower, upper, scale) is a SpecialValues.NA value.
        """
        if self.records is None:
            return None

        mask = SpecialValues.isNA(self.records[self._attributes]).any(axis=1)
        self.records = self.records[~mask].reset_index(drop=True)

    def dropUndef(self) -> None:
        """
        Drops records from the symbol that contain UNDEF (Undefined) values.

        This method removes any record where at least one of its attributes
        (level, marginal, lower, upper, scale) is a SpecialValues.UNDEF value.
        """
        if self.records is None:
            return None

        mask = SpecialValues.isUndef(self.records[self._attributes]).any(axis=1)
        self.records = self.records[~mask].reset_index(drop=True)

    def dropEps(self) -> None:
        """
        Drops records from the symbol that contain EPS (Epsilon) values.

        This method removes any record where at least one of its attributes
        (level, marginal, lower, upper, scale) is a SpecialValues.EPS value.
        """
        if self.records is None:
            return None

        mask = SpecialValues.isEps(self.records[self._attributes]).any(axis=1)
        self.records = self.records[~mask].reset_index(drop=True)

    def dropMissing(self) -> None:
        """
        Drops records from the symbol that contain missing (NaN) values.

        This method removes any record where at least one of its attributes
        (level, marginal, lower, upper, scale) is missing (pandas NaN).
        """
        if self.records is None:
            return None

        mask = pd.isna(self.records[self._attributes]).any(axis=1)
        self.records = self.records[~mask].reset_index(drop=True)

    def toValue(self, column: str | None = None) -> float:
        """
        Returns the numerical value of a specified attribute for a scalar symbol.

        Parameters
        ----------
        column : str | None, optional
            The attribute to extract (e.g., "level", "marginal", "lower", "upper", "scale").
            If None, defaults to "level".

        Returns
        -------
        float
            The floating-point value of the requested attribute.

        Raises
        ------
        TypeError
            If the symbol is not a scalar (dimension > 0) or if an invalid column name is provided.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> v = gp.Variable(m, name="v")
        >>> v.l[...] = 15.5
        >>> v.toValue(column="level")
        np.float64(15.5)

        """
        from gamspy._symbols.utils import toValueVariableEquation

        return toValueVariableEquation(self, column=column)

    def toList(self, columns: str | list[str] | None = None) -> list:
        """
        Converts the specified attributes of the symbol records to a Python list.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            The attribute column(s) to include (e.g., "level", "marginal", "lower", "upper", "scale").
            If None, defaults to "level".

        Returns
        -------
        list
            A list containing the requested attribute values. For scalar symbols, it returns a list
            of tuples containing the attributes. For multi-dimensional symbols, it returns a list
            of tuples where domain indices are followed by the requested attributes. Returns an empty
            list if there are no records.

        Examples
        --------
        >>> import gamspy as gp
        >>> import numpy as np
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> v = gp.Variable(m, name="v", domain=[i])
        >>> v.setRecords(np.array([1.0, 2.0]))
        >>> v.toList(columns="level")
        [('A', 1.0), ('B', 2.0)]

        """
        from gamspy._symbols.utils import toListVariableEquation

        return toListVariableEquation(self, columns=columns)

    def toDict(
        self,
        columns: str | list[str] | None = None,
        orient: str | None = None,
    ) -> dict:
        """
        Converts the records of a non-scalar symbol to a Python dictionary.

        Parameters
        ----------
        columns : str | list[str] | None, optional
            The attribute column(s) to extract (e.g., "level", "marginal"). If None, defaults to "level".
        orient : str | None, optional
            The format of the dictionary. Options are:

            - "natural" (default): Maps domain elements to values. If multiple columns are requested,
              the value becomes a dictionary mapping attributes to their values.
            - "columns": Returns a dictionary of columns, mimicking a pandas DataFrame structure.

        Returns
        -------
        dict
            A dictionary containing the requested symbol attributes. Returns an empty dict if there are no records.

        Raises
        ------
        TypeError
            If the symbol is a scalar, or if an invalid column name is provided.

        Examples
        --------
        >>> import gamspy as gp
        >>> import numpy as np
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> v = gp.Variable(m, name="v", domain=[i])
        >>> v.setRecords(np.array([10.0, 20.0]))
        >>> v.toDict(columns="level")
        {'A': 10.0, 'B': 20.0}

        """
        from gamspy._symbols.utils import toDictVariableEquation

        return toDictVariableEquation(self, columns=columns, orient=orient)

    def _setRecords(
        self: Variable | Equation,
        records: VarEquRecordsType,
        *,
        uels_on_axes: bool = False,
        drop_domain_violations: bool = False,
    ) -> None:
        VarEquIngestor(self).ingest(records, uels_on_axes=uels_on_axes)
        self._handle_domain_violations(drop=drop_domain_violations)

    def pivot(
        self: Variable | Equation,
        index: str | list | None = None,
        columns: str | list | None = None,
        value: str | None = None,
        fill_value: int | float | str | None = None,
    ) -> pd.DataFrame:
        """
        Pivots the specified attribute of the symbol records into a two-dimensional pandas DataFrame.
        This isolates a specific attribute column (e.g., "level" or "marginal") and pivots the data across the
        specified index and column domains.

        Parameters
        ----------
        index : str | list | None, optional
            Column(s) to use for the new frame's index. If None, defaults to all domain labels except the last dimension.
        columns : str | list | None, optional
            Column(s) to use for the new frame's columns. If None, defaults to the last dimension of the domain labels.
        value : str | None, optional
            The specific symbol attribute to pivot (e.g., "level", "marginal", "lower", "upper", "scale"). If None, defaults to "level".
        fill_value : int | float | str | None, optional
            Value used to fill missing data created by the pivot operation. Defaults to 0.0.

        Returns
        -------
        pd.DataFrame
            The pivoted DataFrame representing the specified attribute.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> j = gp.Set(m, name="j", records=["X", "Y"])
        >>> v = gp.Variable(m, name="v", domain=[i, j])
        >>> # Assuming variable has been solved/populated
        >>> df_level = v.pivot(value="level")  # doctest: +SKIP

        """
        return pivot_variable(self, index, columns, value, fill_value)

    def generateRecords(
        self: Variable | Equation,
        density: int | float | list | None = None,
        func: dict[str, Callable] | None = None,
        seed: int | None = None,
    ) -> None:
        """
        Automatically generates records for the symbol based on a specified density and optional
        attribute-specific generation functions.

        By default, the "level" attribute is populated with uniformly distributed floats between
        0.0 and 1.0, while all other attributes (e.g., marginal, lower, upper) are initialized to
        the symbol's default record limits.

        Parameters
        ----------
        density : int | float | list | None, optional
            The target density for the generated records on the interval [0, 1].
            * A single numeric value applies to the overall cartesian product.
            * A list applies specific densities to each domain independently.
            * Defaults to 1.0.
        func : dict[str, Callable] | None, optional
            A dictionary mapping attribute strings (e.g., "level", "marginal") to custom callables.
            If provided, each callable is invoked as `func(seed=seed, size=(num_records,))`.
            Attributes not specified in the dictionary fallback to the symbol's defaults.
        seed : int | None, optional
            A random seed for reproducibility during domain sampling and value generation.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> v = gp.Variable(m, name="v", type="positive", domain=[i])
        >>> v.generateRecords(seed=42)
        >>> e = gp.Equation(m, name="e", domain=i)
        >>> e.generateRecords(seed=42)

        """
        generate_records_variable(self, density, func, seed)

    def equals(
        self: Variable | Equation,
        other: Variable | Equation,
        columns: str | list[str] | None = None,
        check_meta_data: bool = True,
        rtol: int | float | None = None,
        atol: int | float | None = None,
    ) -> bool:
        """
        Compares this symbol with another symbol to evaluate structural and numerical equality across specified attributes.

        This method verifies dimensions, domain types, and data structure. It then performs an outer merge to match domains
        and checks the specified attribute columns for strict special value equivalence (EPS, NA, UNDEF) and numeric
        closeness (using relative and absolute tolerances).

        Parameters
        ----------
        other : Variable | Equation
            The other Variable or Equation object to compare against.
        columns : str | list[str] | None, optional
            The specific attribute column(s) to evaluate (e.g., ["level", "marginal"]). If None, defaults to all symbol attributes (`_attributes`).
        check_meta_data : bool, optional
            If True, verifies that the symbol names and descriptions match exactly. Defaults to True.
        rtol : int | float | None, optional
            Relative tolerance used for numeric evaluation via `np.isclose`. Defaults to 0.0.
        atol : int | float | None, optional
            Absolute tolerance used for numeric evaluation via `np.isclose`. Defaults to 0.0.

        Returns
        -------
        bool
            True if the symbols are structurally identical and the evaluated attributes are equivalent within the specified tolerances; False otherwise.

        Examples
        --------
        >>> import gamspy as gp
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> v1 = gp.Variable(m, name="v1", type="positive", domain=[i])
        >>> v2 = gp.Variable(m, name="v2", type="positive", domain=[i])
        >>> v1.equals(v2, check_meta_data=False)
        True

        """
        return equals_variable(self, other, columns, check_meta_data, rtol, atol)

    def toSparseCoo(self, column: str = "level") -> coo_matrix | None:
        """
        Converts a specified attribute column of the symbol's records to a SciPy sparse
        COOrdinate format (coo_matrix).

        This method is only available for symbols with 2 or fewer dimensions.
        For scalar symbols (0D), it returns a 1x1 matrix. For 1D symbols,
        it returns a 1xN matrix. For 2D symbols, it returns an MxN matrix.

        Parameters
        ----------
        column : str, optional
            The attribute column to convert (e.g., "level", "marginal", "lower",
            "upper", "scale"). Defaults to "level".

        Returns
        -------
        coo_matrix | None
            A SciPy sparse COO matrix containing the specified attribute values.
            Returns None if there are no records.

        Raises
        ------
        TypeError
            If the `column` argument is not a string, or if it is not a valid attribute
            for the symbol.
        ValidationError
            If the symbol has a dimension greater than 2.

        Examples
        --------
        >>> import gamspy as gp
        >>> import numpy as np
        >>> m = gp.Container()
        >>> i = gp.Set(m, name="i", records=["A", "B"])
        >>> j = gp.Set(m, name="j", records=["X", "Y"])
        >>> v = gp.Variable(m, name="v", domain=[i, j])
        >>> v.setRecords(np.array([[1.5, 0], [0, 2.5]]))
        >>> sparse_mat = v.toSparseCoo(column="level")  # doctest: +SKIP

        """
        return self._toSparseCoo(self._validate_column(column))

    def toDense(self, column: str = "level") -> np.ndarray:
        """
        Convert column to a dense numpy.array format

        Parameters
        ----------
        column : str, optional
            The column to convert, by default "level"

        Returns
        -------
        np.ndarray
            A column to a dense numpy.array format
        """
        from gamspy._symbols.utils import scalar_value

        column = self._validate_column(column)

        if self.is_scalar and self.records is not None:
            return np.array(
                scalar_value(self.records, column, self._default_records[column]),
                dtype=float,
            )

        return self._toDense(column, self._default_records[column])
