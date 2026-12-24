from __future__ import annotations

import itertools
from collections import UserDict
from enum import Enum
from typing import TYPE_CHECKING, TypeVar, overload

from gams.core.gdx import (
    GMS_DT_EQU,
    GMS_DT_PAR,
    GMS_DT_SET,
    GMS_DT_VAR,
    GMS_EQUTYPE_B,
    GMS_EQUTYPE_E,
    GMS_EQUTYPE_G,
    GMS_EQUTYPE_L,
    GMS_EQUTYPE_N,
    GMS_EQUTYPE_X,
    GMS_MAX_INDEX_DIM,
    GMS_SSSIZE,
    GMS_UEL_IDENT_SIZE,
    GMS_VARTYPE_BINARY,
    GMS_VARTYPE_FREE,
    GMS_VARTYPE_INTEGER,
    GMS_VARTYPE_NEGATIVE,
    GMS_VARTYPE_POSITIVE,
    GMS_VARTYPE_SEMICONT,
    GMS_VARTYPE_SEMIINT,
    GMS_VARTYPE_SOS1,
    GMS_VARTYPE_SOS2,
)

if TYPE_CHECKING:
    from collections.abc import ItemsView, KeysView, Mapping, ValuesView

GAMS_SYMBOL_MAX_LENGTH = GMS_UEL_IDENT_SIZE - 1
GAMS_UEL_MAX_LENGTH = GMS_UEL_IDENT_SIZE - 1
GAMS_DESCRIPTION_MAX_LENGTH = GMS_SSSIZE - 1
GAMS_MAX_INDEX_DIM = GMS_MAX_INDEX_DIM


_VT = TypeVar("_VT")
_T = TypeVar("_T")

_MISSING = object()


class CasePreservingDict(UserDict[str, _VT]):
    def __init__(self, *args: Mapping[str, _VT], **kwargs: _VT) -> None:
        self._casefolded_key_map: dict[str, str] = {}
        super().__init__(*args, **kwargs)

    def __contains__(self, key: str) -> bool:
        return key.casefold() in self._casefolded_key_map

    def __delitem__(self, key: str) -> None:
        del self.data[self._casefolded_key_map[key.casefold()]]
        del self._casefolded_key_map[key.casefold()]

    def __setitem__(self, key: str, item: _VT) -> None:
        key_cf = key.casefold()

        if key_cf not in self._casefolded_key_map:
            self.data[key] = item
            self._casefolded_key_map[key_cf] = key
        else:
            self.data[self._casefolded_key_map[key_cf]] = item

    def __getitem__(self, key: str) -> _VT:
        return self.data[self._casefolded_key_map[key.casefold()]]

    @overload
    def pop(self, key: str) -> _VT: ...
    @overload
    def pop(self, key: str, default: _VT | _T) -> _VT | _T: ...
    def pop(self, key: str, default: object = _MISSING) -> object:
        key_cf = key.casefold()
        if key_cf not in self._casefolded_key_map:
            if default is _MISSING:
                raise KeyError(key)
            return default

        a = self.data.pop(self._casefolded_key_map[key_cf])
        del self._casefolded_key_map[key_cf]
        return a

    def get(self, key: str, default: _VT | None = None) -> _VT | None:
        try:
            return self.data.get(self._casefolded_key_map[key.casefold()])
        except KeyError:
            return default

    def copy(self) -> CasePreservingDict[_VT]:
        return CasePreservingDict(self.data)

    def __copy__(self) -> CasePreservingDict[_VT]:
        return self.copy()

    def clear(self) -> None:
        self.data.clear()
        self._casefolded_key_map.clear()

    def setdefault(self, key: str, default: _VT) -> _VT:
        key_cf = key.casefold()
        if key_cf not in self._casefolded_key_map:
            self.__setitem__(key, default)
            return default
        else:
            return self.data[self._casefolded_key_map[key_cf]]

    def popitem(self) -> tuple[str, _VT]:
        key, item = self.data.popitem()
        del self._casefolded_key_map[key.casefold()]
        return key, item

    def items(self) -> ItemsView[str, _VT]:
        return self.data.items()

    def keys(self) -> KeysView[str]:
        return self.data.keys()

    def values(self) -> ValuesView[_VT]:
        return self.data.values()


class DomainStatus(Enum):
    UNKNOWN = 0
    none = 1
    relaxed = 2
    regular = 3


class DataSource(Enum):
    """
    Where the records of a symbol must be read from. A frozen model is not a
    member because the symbol stores the FrozenModel to read from itself:
    a container can hold more than one frozen model of the same symbol.
    """

    NONE = 0
    """The records are up to date, there is nothing to read."""

    GAMS = 1
    """The GAMS state is the up to date. Read from GAMS."""

    def __bool__(self) -> bool:
        return self is not DataSource.NONE


GAMS_VARIABLE_SUBTYPES: dict[int, str] = {
    GMS_VARTYPE_BINARY: "binary",
    GMS_VARTYPE_INTEGER: "integer",
    GMS_VARTYPE_POSITIVE: "positive",
    GMS_VARTYPE_NEGATIVE: "negative",
    GMS_VARTYPE_FREE: "free",
    GMS_VARTYPE_SOS1: "sos1",
    GMS_VARTYPE_SOS2: "sos2",
    GMS_VARTYPE_SEMICONT: "semicont",
    GMS_VARTYPE_SEMIINT: "semiint",
}

TRANSFER_TO_GAMS_VARIABLE_SUBTYPES = {v: k for k, v in GAMS_VARIABLE_SUBTYPES.items()}

GAMS_EQUATION_SUBTYPES = {
    GMS_EQUTYPE_E: "eq",
    GMS_EQUTYPE_G: "geq",
    GMS_EQUTYPE_L: "leq",
    GMS_EQUTYPE_N: "nonbinding",
    GMS_EQUTYPE_X: "external",
    GMS_EQUTYPE_B: "boolean",
}

TRANSFER_TO_GAMS_EQUATION_SUBTYPES = {v: k for k, v in GAMS_EQUATION_SUBTYPES.items()}


EQU_TYPE = {
    "eq": "eq",
    "geq": "geq",
    "leq": "leq",
    "nonbinding": "nonbinding",
    "external": "external",
    "boolean": "boolean",
    "=e=": "eq",
    "e": "eq",
    "=g=": "geq",
    "g": "geq",
    "=l=": "leq",
    "l": "leq",
    "=n=": "nonbinding",
    "n": "nonbinding",
    "=x=": "external",
    "x": "external",
    "=b=": "boolean",
    "b": "boolean",
}


# equivalents
EPS = set(map("".join, itertools.product(*zip("EPS", "eps", strict=True))))
UNDEF = set(
    list(map("".join, itertools.product(*zip("UNDEF", "undef", strict=True))))
    + list(map("".join, itertools.product(*zip("UNDF", "undf", strict=True))))
)
NA = set(map("".join, itertools.product(*zip("NA", "na", strict=True))))

SET_ATTRIBUTES = ("element_text",)
PARAMETER_ATTRIBUTES = ("value",)
VAR_EQU_ATTRIBUTES = ("level", "marginal", "lower", "upper", "scale")
VAR_EQU_ATTRIBUTE_SUFFIXES = {
    "level": "l",
    "marginal": "m",
    "lower": "lo",
    "upper": "up",
    "scale": "scale",
}
SYMBOL_ATTRIBUTES = {
    GMS_DT_SET: SET_ATTRIBUTES,
    GMS_DT_PAR: PARAMETER_ATTRIBUTES,
    GMS_DT_VAR: VAR_EQU_ATTRIBUTES,
    GMS_DT_EQU: VAR_EQU_ATTRIBUTES,
}

# Autogenerated symbol prefix for model attributes
ATTR_PREFIX = "autogenerated_"

# Prefix of temporary symbols. GAMS cannot undeclare a symbol, so they stay in the GAMS
# state after they are removed from the container and must be recognizable by name.
TEMP_PREFIX = "gpautotemp_"

# GAMS name -> GAMSPy name
MODEL_ATTRIBUTE_MAP = {
    "domUsd": "_num_domain_violations",
    "etAlg": "_algorithm_time",
    "etSolve": "_total_solve_time",
    "etSolver": "_total_solver_time",
    "handle": "_handle",
    "iterUsd": "_num_iterations",
    "marginals": "_marginals",
    "maxInfes": "_max_infeasibility",
    "meanInfes": "_mean_infeasibility",
    "modelStat": "_status",
    "nodUsd": "_num_nodes_used",
    "number": "_solve_number",
    "numDepnd": "_num_dependencies",
    "numDVar": "_num_discrete_variables",
    "numEqu": "_num_equations",
    "numInfes": "_num_infeasibilities",
    "numNLIns": "_num_nonlinear_insts",
    "numNLNZ": "_num_nonlinear_zeros",
    "numNOpt": "_num_nonoptimalities",
    "numNZ": "_num_nonzeros",
    "numRedef": "_num_mcp_redefinitions",
    "numVar": "_num_variables",
    "numVarProj": "_num_bound_projections",
    "objEst": "_objective_estimation",
    "objVal": "_objective_value",
    "procUsed": "_used_model_type",
    "resGen": "_model_generation_time",
    "resUsd": "_solve_model_time",
    "solveStat": "_solve_status",
    "sumInfes": "_sum_infeasibilities",
    "sysVer": "_solver_version",
}
