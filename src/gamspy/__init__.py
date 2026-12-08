from __future__ import annotations

import gamspy.formulations as formulations
import gamspy.math as math
import gamspy.utils as utils
from gamspy._algebra import (
    Card,
    Domain,
    Number,
    Ord,
    Product,
    Sand,
    Smax,
    Smin,
    Sor,
    Sum,
)
from gamspy._algebra.expression import Expression
from gamspy._algebra.sparse import sparse
from gamspy._backend.backend import SolveHandle
from gamspy._backend.engine import EngineClient
from gamspy._backend.neos import NeosClient
from gamspy._config import _set_default_options, get_option, set_options
from gamspy._container import Container
from gamspy._control_flow import Else, ElseIf, For, If, Loop, While
from gamspy._feasibility_relaxation import FeasibilityRelaxation
from gamspy._guss import GUSSScenarioDict
from gamspy._model import FileFormat, Model, ModelStatus, Problem, Sense, SolveStatus
from gamspy._model_instance import ModelInstance
from gamspy._multi_objective import (
    Augmecon2Options,
    MultiObjectiveModel,
    MultiObjectiveOptions,
    MultiObjectiveResult,
    Objective,
    RandomWeightingOptions,
    SandwichingOptions,
)
from gamspy._options import ConvertOptions, FreezeOptions, Options
from gamspy._serialization import deserialize, serialize
from gamspy._special_values import SpecialValues
from gamspy._symbols import (
    Alias,
    Equation,
    EquationType,
    Parameter,
    Set,
    UniverseAlias,
    Variable,
    VariableType,
)
from gamspy._universe import UNIVERSE

from .version import __version__

_ctx_managers: dict[tuple[int, int], Container] = {}
_set_default_options()

__all__ = [
    "Container",
    "Set",
    "Alias",
    "UNIVERSE",
    "UniverseAlias",
    "Parameter",
    "Variable",
    "Equation",
    "GUSSScenarioDict",
    "Model",
    "ModelInstance",
    "FeasibilityRelaxation",
    "Problem",
    "Sense",
    "VariableType",
    "EquationType",
    "ModelStatus",
    "SolveHandle",
    "SolveStatus",
    "Sum",
    "Product",
    "Smax",
    "Smin",
    "Sand",
    "Sor",
    "Domain",
    "Number",
    "Ord",
    "Card",
    "Options",
    "FreezeOptions",
    "ConvertOptions",
    "FileFormat",
    "Expression",
    "EngineClient",
    "NeosClient",
    "math",
    "formulations",
    "utils",
    "SpecialValues",
    "Loop",
    "For",
    "While",
    "If",
    "ElseIf",
    "Else",
    "sparse",
    "__version__",
    "get_option",
    "set_options",
    "serialize",
    "deserialize",
    "Objective",
    "MultiObjectiveModel",
    "MultiObjectiveOptions",
    "MultiObjectiveResult",
    "Augmecon2Options",
    "RandomWeightingOptions",
    "SandwichingOptions",
]
