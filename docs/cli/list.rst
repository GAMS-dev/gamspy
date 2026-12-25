.. meta::
   :description: Reference for the gamspy list command, which lists the available or the installed solvers.

gamspy list
===========

Lists available or installed solvers in the GAMSPy installation.

Usage
-----

::

  gamspy list solvers [OPTIONS]

.. list-table::
   :widths: 20 20 20 40
   :header-rows: 1

   * - Option
     - Short
     - Default
     - Description
   * - -\-all 
     - -a
     - False
     - Shows all available solvers that can be installed.
   * - -\-defaults
     - -d
     - False
     - Shows default solvers for each problem type.
   * - -\-json
     - 
     - False
     - Prints the solvers and tools as JSON, including the problem types each solver is the default for. With ``--defaults``, prints the default solver for each problem type.

Examples
--------

List installed solvers. A new GAMSPy installation with the demo license prints::

  $ gamspy list solvers
  Solvers:  Optimization engines by problem type
  ┏━━━━━━━━━┳━━━━━━━━┳━━━━━┳━━━━━━┳━━━━━┳━━━━┳━━━━━┳━━━━━━━┳━━━━━┳━━━━━━━┳━━━━━━┳━━━━━┳━━━━━┳━━━━━━━━┳━━━━━━┳━━━━━━━━┳━━━━━━━┓
  ┃ Name    ┃ Status ┃ CNS ┃ DNLP ┃ EMP ┃ LP ┃ MCP ┃ MINLP ┃ MIP ┃ MIQCP ┃ MPEC ┃ NLP ┃ QCP ┃ RMINLP ┃ RMIP ┃ RMIQCP ┃ RMPEC ┃
  ┡━━━━━━━━━╇━━━━━━━━╇━━━━━╇━━━━━━╇━━━━━╇━━━━╇━━━━━╇━━━━━━━╇━━━━━╇━━━━━━━╇━━━━━━╇━━━━━╇━━━━━╇━━━━━━━━╇━━━━━━╇━━━━━━━━╇━━━━━━━┩
  │ CONOPT4 │   ✓*   │  ▪  │  ▪   │     │ ▪  │     │       │     │       │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ CPLEX   │   ✓*   │     │      │     │ ▪  │     │       │  ▪  │   ▪   │      │     │  ▪  │        │  ▪   │   ▪    │       │
  │ PATH    │   ✓*   │  ▪  │      │     │    │  ▪  │       │     │       │      │     │     │        │      │        │       │
  │ SBB     │   ✓*   │     │      │     │    │     │   ▪   │     │   ▪   │      │     │     │        │      │        │       │
  └─────────┴────────┴─────┴──────┴─────┴────┴─────┴───────┴─────┴───────┴──────┴─────┴─────┴────────┴──────┴────────┴───────┘

  Tools:  Utilities and translators, not standalone optimisers
  ┏━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
  ┃ Name    ┃ Status ┃ Description                                     ┃
  ┡━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
  │ CONVERT │   ✓*   │ Translates models to other solver input formats │
  │ KESTREL │   ✓*   │ Submits jobs to remote NEOS solvers             │
  │ NLPEC   │   ✓*   │ Reformulates MCP/MPEC problems as NLP           │
  └─────────┴────────┴─────────────────────────────────────────────────┘

  ✓ fully licensed   * licensed, size limited   ○ licensed; not installed   ✗ not licensed   ▪ supported

List all available solvers::

  $ gamspy list solvers --all
  Solvers:  Optimization engines by problem type
  ┏━━━━━━━━━┳━━━━━━━━┳━━━━━┳━━━━━━┳━━━━━┳━━━━┳━━━━━┳━━━━━━━┳━━━━━┳━━━━━━━┳━━━━━━┳━━━━━┳━━━━━┳━━━━━━━━┳━━━━━━┳━━━━━━━━┳━━━━━━━┓
  ┃ Name    ┃ Status ┃ CNS ┃ DNLP ┃ EMP ┃ LP ┃ MCP ┃ MINLP ┃ MIP ┃ MIQCP ┃ MPEC ┃ NLP ┃ QCP ┃ RMINLP ┃ RMIP ┃ RMIQCP ┃ RMPEC ┃
  ┡━━━━━━━━━╇━━━━━━━━╇━━━━━╇━━━━━━╇━━━━━╇━━━━╇━━━━━╇━━━━━━━╇━━━━━╇━━━━━━━╇━━━━━━╇━━━━━╇━━━━━╇━━━━━━━━╇━━━━━━╇━━━━━━━━╇━━━━━━━┩
  │ BARON   │   ○*   │  ▪  │  ▪   │     │ ▪  │     │   ▪   │  ▪  │   ▪   │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ CBC     │   ○*   │     │      │     │ ▪  │     │       │  ▪  │       │      │     │     │        │  ▪   │        │       │
  │ CONOPT3 │   ○*   │  ▪  │  ▪   │     │ ▪  │     │       │     │       │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ CONOPT4 │   ✓*   │  ▪  │  ▪   │     │ ▪  │     │       │     │       │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ COPT    │   ○*   │     │      │     │ ▪  │     │       │  ▪  │   ▪   │      │     │  ▪  │        │  ▪   │   ▪    │       │
  │ CPLEX   │   ✓*   │     │      │     │ ▪  │     │       │  ▪  │   ▪   │      │     │  ▪  │        │  ▪   │   ▪    │       │
  │ CUOPT   │   ○    │     │      │     │ ▪  │     │       │  ▪  │   ▪   │      │     │  ▪  │        │  ▪   │   ▪    │       │
  │ DE      │   ○*   │     │      │  ▪  │    │     │       │     │       │      │     │     │        │      │        │       │
  │ DICOPT  │   ○*   │     │      │     │    │     │   ▪   │     │   ▪   │      │     │     │        │      │        │       │
  │ GUROBI  │   ○*   │     │  ▪   │     │ ▪  │     │   ▪   │  ▪  │   ▪   │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ HIGHS   │   ○*   │     │      │     │ ▪  │     │       │  ▪  │       │      │     │     │        │  ▪   │        │       │
  │ IPOPT   │   ○*   │  ▪  │  ▪   │     │ ▪  │     │       │     │       │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ IPOPTH  │   ○*   │  ▪  │  ▪   │     │ ▪  │     │       │     │       │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ KNITRO  │   ○*   │  ▪  │  ▪   │     │ ▪  │  ▪  │   ▪   │     │   ▪   │  ▪   │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │   ▪   │
  │ MILES   │   ○*   │     │      │     │    │  ▪  │       │     │       │      │     │     │        │      │        │       │
  │ MINOS   │   ○*   │  ▪  │  ▪   │     │ ▪  │     │       │     │       │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ MOSEK   │   ○*   │     │  ▪   │     │ ▪  │     │   ▪   │  ▪  │   ▪   │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ PATH    │   ✓*   │  ▪  │      │     │    │  ▪  │       │     │       │      │     │     │        │      │        │       │
  │ PATHNLP │   ○*   │     │  ▪   │     │ ▪  │     │       │     │       │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ SBB     │   ✓*   │     │      │     │    │     │   ▪   │     │   ▪   │      │     │     │        │      │        │       │
  │ SCIP    │   ○*   │  ▪  │  ▪   │     │    │     │   ▪   │  ▪  │   ▪   │      │  ▪  │  ▪  │   ▪    │      │   ▪    │       │
  │ SHOT    │   ○*   │     │      │     │    │     │   ▪   │     │   ▪   │      │     │     │        │      │        │       │
  │ SNOPT   │   ○*   │  ▪  │  ▪   │     │ ▪  │     │       │     │       │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  │ SOPLEX  │   ○*   │     │      │     │ ▪  │     │       │     │       │      │     │     │        │  ▪   │        │       │
  │ XPRESS  │   ○*   │  ▪  │  ▪   │     │ ▪  │     │   ▪   │  ▪  │   ▪   │      │  ▪  │  ▪  │   ▪    │  ▪   │   ▪    │       │
  └─────────┴────────┴─────┴──────┴─────┴────┴─────┴───────┴─────┴───────┴──────┴─────┴─────┴────────┴──────┴────────┴───────┘

  Tools:  Utilities and translators, not standalone optimisers
  ┏━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
  ┃ Name      ┃ Status ┃ Description                                                         ┃
  ┡━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
  │ CONVERT   │   ✓*   │ Translates models to other solver input formats                     │
  │ EXAMINER  │   ○*   │ Validates solutions and checks model properties                     │
  │ EXAMINER2 │   ○*   │ Extended solution validation with detailed diagnostics (deprecated) │
  │ KESTREL   │   ✓*   │ Submits jobs to remote NEOS solvers                                 │
  │ MPSGE     │   ○*   │ General equilibrium modelling via Arrow-Debreu                      │
  │ NLPEC     │   ✓*   │ Reformulates MCP/MPEC problems as NLP                               │
  │ RESHOP    │   ○*   │ Reformulation and decomposition for MCP/MPEC                        │
  └───────────┴────────┴─────────────────────────────────────────────────────────────────────┘

  ✓ fully licensed   * licensed, size limited   ○ licensed; not installed   ✗ not licensed   ▪ supported

List default solvers for each problem type. The default solvers are different if a free personal license is installed::

  $ gamspy list solvers --defaults
  ┏━━━━━━━━━┳━━━━━━━━━┓
  ┃ Problem ┃ Solver  ┃
  ┡━━━━━━━━━╇━━━━━━━━━┩
  │ CNS     │ PATH    │
  │ DNLP    │ CONOPT  │
  │ EMP     │ CONVERT │
  │ LP      │ CPLEX   │
  │ MCP     │ PATH    │
  │ MINLP   │ SBB     │
  │ MIP     │ CPLEX   │
  │ MIQCP   │ SBB     │
  │ MPEC    │ NLPEC   │
  │ NLP     │ CONOPT  │
  │ QCP     │ CONOPT  │
  │ RMINLP  │ CONOPT  │
  │ RMIP    │ CPLEX   │
  │ RMIQCP  │ CONOPT  │
  │ RMPEC   │ NLPEC   │
  └─────────┴─────────┘

.. note::
    For a complete list of solvers and their capabilities, visit: https://www.gams.com/latest/docs/S_MAIN.html#SOLVERS_MODEL_TYPES
