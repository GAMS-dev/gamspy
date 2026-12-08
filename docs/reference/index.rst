.. _reference:

.. meta::
   :description: The GAMSPy API Reference documents every class, function, and module — Container, Set, Alias, Parameter, Variable, Equation, Model, and the math and formulations modules.
   :keywords: GAMSPy, gamspy, GAMS, gams, API reference, Python, Container, Set, Alias, Parameter, Variable, Equation, Model, formulations

API Reference
=============

.. toctree::
   :caption: Container and Symbols
   :class: api-group
   :maxdepth: 1

   gamspy._container
   gamspy._symbols.set
   gamspy._symbols.alias
   gamspy._symbols.universe_alias
   gamspy._symbols.parameter
   gamspy._symbols.variable
   gamspy._symbols.equation
   gamspy.UNIVERSE
   gamspy.SpecialValues
   gamspy.serialize
   gamspy.deserialize

.. toctree::
   :caption: Models and Solving
   :class: api-group
   :maxdepth: 1

   gamspy._model
   gamspy._multi_objective
   gamspy.GUSSScenarioDict
   gamspy.Problem
   gamspy.Sense
   gamspy.Options
   gamspy.FreezeOptions
   gamspy.ConvertOptions

.. toctree::
   :caption: Expressions and Operations
   :class: api-group
   :maxdepth: 1

   gamspy.Expression
   gamspy._algebra.domain
   gamspy._algebra.number
   gamspy.Sum
   gamspy.Product
   gamspy.Smax
   gamspy.Smin
   gamspy.Sand
   gamspy.Sor
   gamspy.Ord
   gamspy.Card
   gamspy.sparse

.. toctree::
   :caption: Remote Execution
   :class: api-group
   :maxdepth: 1

   gamspy._engine
   gamspy._neos

.. toctree::
   :caption: Configuration
   :class: api-group
   :maxdepth: 1

   gamspy.set_options
   gamspy.get_option

.. toctree::
   :caption: Modules
   :class: api-group
   :maxdepth: 1

   gamspy.math
   gamspy.formulations
   gamspy.utils
   gamspy.cli
   gamspy.exceptions

.. toctree::
   :caption: GAMS-like Control Flow
   :class: api-group
   :maxdepth: 1

   gamspy.Loop
   gamspy.For
   gamspy.While
   gamspy.If
   gamspy.ElseIf
   gamspy.Else
   