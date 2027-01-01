.. _model:

.. meta::
   :description: Documentation of GAMSPy Model (gamspy.Model)
   :keywords: Model, solve, GAMSPy, gamspy, mathematical modeling, sparsity, performance

*****
Model
*****

To create a model, you must instantiate the :meth:`gamspy.Model <gamspy.Model>` class. 
This instance defines the scope of the problem, including which equations are included, 
the direction of optimization, and the problem type.

**Essential Components**

When initializing a model, you typically provide: 

* **Equations**: A list of equations to define the constraints.
* **Problem**: The type of mathematical problem (e.g. :meth:`LP <gamspy.Problem.LP>`, :meth:`NLP <gamspy.Problem.NLP>`, etc.).
* **Sense**: The direction of optimization (:meth:`MIN <gamspy.Sense.MIN>`, :meth:`MAX <gamspy.Sense.MAX>`, or :meth:`FEASIBILITY <gamspy.Sense.FEASIBILITY>`).
* **Objective**: The expression or variable to be optimized.

**Example: A Simple Knapsack Model**

Here is the general syntax for defining a model, illustrated by a knapsack problem: ::

    import gamspy as gp

    # 1. Define Container and Symbols
    m = gp.Container()
    i = gp.Set(m, description="items")
    p = gp.Parameter(m, description="profits", domain=i)
    w = gp.Parameter(m, description="weights", domain=i)
    c = gp.Parameter(m, description="capacity")
    x = gp.Variable(m, domain=i, type=gp.VariableType.BINARY)

    # 2. Define Equations
    capacity_restriction = gp.Equation(m, definition=gp.Sum(i, w[i] * x[i]) <= c)

    # 3. Instantiate the Model
    knapsack = gp.Model(
        m,
        equations=m.getEquations(), # Automatically grabs all equations in the container
        problem=gp.Problem.MIP,     # Mixed Integer Program
        sense=gp.Sense.MAX,         # Maximize profit
        objective=gp.Sum(i, p[i] * x[i]),
    )

.. note::
    If no name is provided, GAMSPy uses the name of the Python variable the model is
    assigned to (``knapsack`` above) by default. If that name is already taken by a model or a symbol,
    or cannot be determined, a unique name is generated instead. This behavior can be changed via
    ``USE_PY_VAR_NAME`` configuration. See :ref:`setting_gamspy_configurations`.

.. note::
    If you create a model with the name of an existing model, e.g.
    ``gp.Model(m, "knapsack", ...)`` again, GAMSPy redefines and returns the existing model
    instead of creating a new one, as it does for symbols. A frozen model has to be
    unfrozen first.

Classification of Models
========================
You must specify the correct model type (e.g., LP, NLP) before solving. GAMSPy verifies 
that your formulation matches the specified type and will issue an error if there is a 
mismatch (e.g., using nonlinear terms in a generic LP model).

========== ==========================================================
Model Type Model Type Description
========== ==========================================================
  LP       Linear Program   
 NLP       Nonlinear Program
 QCP       Quadratically Constrained Program
DNLP       Discontinuous Nonlinear Program
 MIP       Mixed Integer Program
RMIP       Relaxed Mixed Integer Program
MINLP      Mixed Integer Nonlinear Program
RMINLP     Relaxed Mixed Integer Nonlinear Program
MIQCP      Mixed Integer Quadratically Constrained Program
RMIQCP     Relaxed Mixed Integer Quadratically Constrained Program
MCP        Mixed Complementarity Problem
CNS        Constrained Nonlinear System
MPEC       Mathematical Programs with Equilibrium Constraints	
RMPEC      Relaxed Mathematical Program with Equilibrium Constraints
EMP        Extended Mathematical Program
========== ==========================================================

.. tip::

    Some problems allow multiple valid types. For example, a model with binary variables 
    can be solved as a :meth:`MIP <gamspy.Problem.MIP>` (exact integer solution) or an 
    :meth:`RMIP <gamspy.Problem.RMIP>` (Relaxed MIP, treating integers as continuous).

All model types are exposed with :meth:`Problem <gamspy.Problem>` enum, but the problem type
can be specified as a string as well.

Also the direction types of the optimization (:meth:`MIN <gamspy.Sense.MIN>`,
:meth:`MAX <gamspy.Sense.MAX>`, or :meth:`FEASIBILITY <gamspy.Sense.FEASIBILITY>`) are
exposed with :meth:`Sense <gamspy.Sense>` enum but it can be specified as a string similarly.

Solving a Model
===============

Once defined, you trigger the optimization using the :meth:`solve <gamspy.Model.solve>` method. 

**Basic Solve**

In most cases, calling :meth:`model.solve() <gamspy.Model.solve>` without arguments is sufficient. 
GAMSPy will use the default solver, problem type, sense and options for your problem type: ::

    summary = model.solve()

The function returns a Pandas DataFrame summarizing the run, including the name of the solver, 
solver status, objective value, and solve time.

.. warning::

    Check :meth:`model.status <gamspy.Model.status>` before using variable
    values. The model status indicates whether a feasible or optimal solution
    was found. Calling ``solve()`` without an error does not guarantee that a
    solution was found.

    If no feasible solution is found, variable levels may remain unchanged:
    they can still contain initial values, including zero, or values from a
    previous solve. A solver may also return an infeasible point and update the
    levels. These values must not be treated as a feasible solution.

For example, the aformentioned knapsack problem would look like the following with the solve statement: ::

    import gamspy as gp

    m = gp.Container()
    i = gp.Set(m, description="items")
    p = gp.Parameter(m, description="profits", domain=i)
    w = gp.Parameter(m, description="weights", domain=i)
    c = gp.Parameter(m, description="capacity")
    x = gp.Variable(m, "x", domain=i, type=gp.VariableType.BINARY)

    capacity_restriction = gp.Equation(m, definition=gp.Sum(i, w[i] * x[i]) <= c)

    knapsack = gp.Model(
        m,
        equations=m.getEquations(),
        problem=gp.Problem.MIP,
        sense=gp.Sense.MAX,
        objective=gp.Sum(i, p[i] * x[i]),
    )
    summary = knapsack.solve()  # This is the only line added.

.. note::

    The data for the model was omitted on purpose to show that GAMSPy does not need data to define the model. 
    See the full implementation with example data here: 
    https://github.com/GAMS-dev/gamspy-examples/blob/master/models/knapsack/knapsack.py

For this MIP example, the following code uses the results only if a globally
optimal solution was found: ::

    print(knapsack.status)
    print(knapsack.solve_status)

    if knapsack.status == gp.ModelStatus.OptimalGlobal:
        print(x.l.records)
    else:
        print("No globally optimal solution was reported. Check the solver log.")

An equation that generates no rows, for example because its domain set has
no records, usually means that data is missing. After a solve that found a
solution, GAMSPy then issues an :class:`~gamspy.exceptions.EmptyEquationWarning`
for each such equation. It is a regular Python warning, so the standard filters
turn it into an error or silence it for equations that are empty on purpose: ::

    import warnings

    warnings.simplefilter("error", gp.exceptions.EmptyEquationWarning)
    warnings.filterwarnings(
        "ignore", message="Equation `cuts` ", category=gp.exceptions.EmptyEquationWarning
    )


Specifying A Solver
-------------------

In most cases, calling the :meth:`solve <gamspy.Model.solve>` function without any parameters is sufficient. 
In this scenario, the default solver depending on the problem type, default options will be used. 
However, users who require more control can specify the solver, general options, and solver-specific 
options. 

All installed solvers on your system can be queried by running the following command: ::

    gamspy list solvers

To see all available solvers that can be installed and used, run the following command.::

    gamspy list solvers -a

Let's say we want to use [HIGHS](https://highs.dev/) solver to solve the same knapsack problem. One can 
install highs with: ::

    gamspy install solver highs

Then, change the solver as follow: ::

    summary = knapsack.solve(solver="highs")  # This is the only line changed.

This solve statement will use highs solver instead of the default solver.


Redirecting Output
------------------

By default, solver output does not stream into the terminal to avoid cluttering your terminal.
The output of the solver can be redirected to a file, to standard output or to any 
custom stream that supports ``write`` and ``flush`` operations by specifying the ``output`` parameter in 
the :meth:`solve <gamspy.Model.solve>` function.::
    
    import gamspy as gp

    m = gp.Container()
    i = gp.Set(m, description="items")
    p = gp.Parameter(m, description="profits", domain=i)
    w = gp.Parameter(m, description="weights", domain=i)
    c = gp.Parameter(m, description="capacity")
    x = gp.Variable(m, "x", domain=i, type=gp.VariableType.BINARY)

    capacity_restriction = gp.Equation(m, definition=gp.Sum(i, w[i] * x[i]) <= c)

    knapsack = gp.Model(
        m,
        equations=m.getEquations(),
        problem=gp.Problem.MIP,
        sense=gp.Sense.MAX,
        objective=gp.Sum(i, p[i] * x[i]),
    )

    # redirect output to standard output (your console)
    summary = knapsack.solve(output=sys.stdout)

    # redirect output to a file
    with open("my_out_file", "w") as file:
        knapsack.solve(output=file)

    # redirect to custom stream
    class MyStream:
        def write(self, data):
            logger.info(data.strip())

        def flush(self): ...
    
    my_stream = MyStream()
    knapsack.solve(output=my_stream)

Solver Options
==============

You can fine-tune the solution process using Solve Options (generic GAMS options) and 
Solver Options (specific to the algorithm, like CPLEX or Gurobi settings).

.. _solve_options:

Generic Solve Options
---------------------

Solve options can be specified using the :meth:`gamspy.Options` class. These control 
high-level behavior, such as iteration limits or time limits. For example: ::

    import gamspy as gp

    m = gp.Container()
    ... # Definition of your model
    model = gp.Model(m, equations=m.getEquations(), problem=gp.Problem.LP, sense=gp.Sense.MAX, objective=z)
    model.solve(options=gp.Options(iteration_limit=2))

**Commonly Used Options**

* **time_limit**: Wall-clock time limit.
* **iteration_limit**: Maximum number of solver iterations.
* **absolute_optimality_gap**: Stop when the gap is below this threshold.
* **threads**: Number of threads/cores to use (if not defined, the solver decides on number of processors to use).

Here is the list of options and their descriptions:

+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| Option                            | Description                                                                       | Possible Values                                                                           |
+===================================+===================================================================================+===========================================================================================+
| cns                               | Default cns solver                                                                | Any solver installed in your system that can solve cns                                    |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| dnlp                              | Default dnlp solver                                                               | Any solver installed in your system that can solve dnlp                                   |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| emp                               | Default emp solver                                                                | Any solver installed in your system that can solve emp                                    |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| lp                                | Default lp solver                                                                 | Any solver installed in your system that can solve lp                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| mcp                               | Default mcp solver                                                                | Any solver installed in your system that can solve mcp                                    |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| minlp                             | Default minlp solver                                                              | Any solver installed in your system that can solve minlp                                  |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| mip                               | Default mip solver                                                                | Any solver installed in your system that can solve mip                                    |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| miqcp                             | Default miqcp solver                                                              | Any solver installed in your system that can solve miqcp                                  |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| mpec                              | Default mpec solver                                                               | Any solver installed in your system that can solve mpec                                   |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| nlp                               | Default nlp solver                                                                | Any solver installed in your system that can solve nlp                                    |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| qcp                               | Default qcp solver                                                                | Any solver installed in your system that can solve qcp                                    |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| rminlp                            | Default rminlp solver                                                             | Any solver installed in your system that can solve rminlp                                 |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| rmip                              | Default rmip solver                                                               | Any solver installed in your system that can solve rmip                                   |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| rmiqcp                            | Default rmiqcp solver                                                             | Any solver installed in your system that can solve rmiqcp                                 |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| rmpec                             | Default rmpec solver                                                              | Any solver installed in your system that can solve rmpec                                  |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| license                           | Path to the license file                                                          | str                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| allow_suffix_in_equation          | Allow variables with suffixes in model algebra                                    | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| allow_suffix_in_limited_variables | Allow domain limited variables with suffixes in model                             | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| append_to_log_file                | Append to the log file instead of overwriting it                                  | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| basis_detection_threshold         | Basis detection threshold                                                         | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| compile_error_limit               | Compile time error limit                                                          | int                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| domain_violation_limit            | Domain violation limit solver default                                             | int                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| generate_name_dict                | Makes names of variables and equations that have been generated by the solve      | bool                                                                                      |
|                                   | statement available to the solver                                                 |                                                                                           |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| enable_scaling                    | Determines whether to employ user-specified variable and equation scaling factors | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| enable_prior                      | Instructs the solver to use the priority branching information. If and how        | bool                                                                                      |
|                                   | priorities are used is solver-dependent.                                          |                                                                                           |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| bypass_solver                     | If True, GAMSPy does not pass the generated model to the solver.                  | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| cutoff                            | Ignore the parts of the branch and bound tree with an objective value worse than  | float                                                                                     |
|                                   | this value                                                                        |                                                                                           |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| default_point                     | Point that is passed to the solver as a basis                                     | 0: User-defined levels and marginals                                                      |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 1: Default levels and marginals                                                           |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 2: Default marginals                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| examine_linearity                 | Solve a nonlinear model as its linear counterpart if it has no active nonlinear   | bool                                                                                      |
|                                   | terms                                                                             |                                                                                           |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| hold_fixed_variables              | Treat fixed variables as constants                                                | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| infeasibility_tolerance           | Tolerance for marking an equation infeasible in the equation listing              | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| iteration_limit                   | Iteration limit of solver                                                         | int                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| keep_temporary_files              | Controls keeping or deletion of process directory and scratch files               | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| listing_file                      | Listing file name                                                                 | Name of the listing file                                                                  |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| loadpoint                         | GDX file that contains the starting point                                         | Path of the GDX file                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| log_file                          | Log file name                                                                     | Name of the log file                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| variable_listing_limit            | Maximum number of columns listed in one variable block                            | int                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| equation_listing_limit            | Maximum number of rows listed in one equation block                               | int                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| min_improvement_threshold         | Minimum improvement required of each new solution in a branch and bound based     | float                                                                                     |
|                                   | solver                                                                            |                                                                                           |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| miro_protect                      | Protect MIRO input symbol records from being re-assigned                          | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| node_limit                        | Node limit in branch and bound tree                                               | int                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| absolute_optimality_gap           | Absolute Optimality criterion solver default                                      | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| relative_optimality_gap           | Relative Optimality criterion solver default                                      | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| memory_tick_interval              | Wait interval between memory monitor checks: ticks = milliseconds                 | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| monitor_process_tree_memory       | Monitor the memory used by the GAMS process tree                                  | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| profile                           | Execution profiling                                                               | 0: No profiling                                                                           |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 1: Minimum profiling                                                                      |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 2: Profiling depth for nested control structures                                          |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| profile_file                      | Write profile information to this file                                            | str                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| profile_tolerance                 | Minimum time a statement must use to appear in profile generated output           | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| projection_tolerance              | Tolerance for setting solution values to a nearby bound when reading a solution   | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| reference_file                    | Symbol reference file                                                             | str                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| time_limit                        | Wall-clock time limit for solver                                                  | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| savepoint                         | Save solver point in GDX file                                                     | 0: No point GDX file is to be saved                                                       |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 1: A point GDX file from the last solve is to be saved                                    |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 2: A point GDX file from every solve is to be saved                                       |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 3: A point GDX file from the last solve is to be saved in the scratch directory           |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 4: A point GDX file from every solve is to be saved in the scratch directory              |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| seed                              | Random number seed                                                                | int                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| report_solution                   | Solution report print option                                                      | 0: Remove solution listings following solves                                              |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 1: Include solution listings following solves                                             |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 2: Suppress all solution information                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| show_os_memory                    |                                                                                   | 0: Show memory reported by internal accounting                                            |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 1: Show resident set size reported by operating system                                    |
|                                   |                                                                                   |                                                                                           |
|                                   |                                                                                   | 2: Show virtual set size reported by operating system                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| solve_link_type                   | Solve link option                                                                 | "disk": The model instance is saved to the scratch directory,                             |
|                                   |                                                                                   | "memory": The model instance is passed to the solver in-memory                            |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| merge_strategy                    | Multiple solve management                                                         | "replace" | "merge" | "clear"                                                             |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| step_summary                      | Summary of computing resources used by job steps                                  | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| suppress_compiler_listing         | Compiler listing option                                                           | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| report_solver_status              | Solver Status file reporting option                                               | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| threads                           | Number of threads to be used by a solver                                          | int                                                                                       |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| try_partial_integer_solution      | Signal the solver to make use of a partial or near-integer-feasible solution      | bool                                                                                      |
|                                   | stored in the current variable values                                             |                                                                                           |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| write_listing_file                | Controls listing file creation                                                    | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| zero_rounding_threshold           | The results of certain operations will be set to zero if abs(result) LE ZeroRes   | float                                                                                     |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+
| report_underflow                  | Report underflow as a warning when abs(results) LE ZeroRes and result set to zero | bool                                                                                      |
+-----------------------------------+-----------------------------------------------------------------------------------+-------------------------------------------------------------------------------------------+

To check all available options, see :meth:`gamspy.Options`.

.. note::

    Solve options can also be created with a dictionary of GAMS options. For example: ::

        import gamspy as gp

        m = gp.Container()
        ... # Definition of your model
        model = gp.Model(m, equations=m.getEquations(), problem=gp.Problem.LP, sense=gp.Sense.MAX, objective=z)
        model.solve(options=gp.Options.fromGams({"reslim": 5, "lp": "gurobi"}))


Solver-Specific Options
-----------------------

In addition to solve options, user can specify solver options as a dictionary. 
These are passed as a dictionary and vary by solver (e.g., Gurobi, CONOPT).::
    
    import gamspy as gp

    m = gp.Container()
    ... # Definition of your model
    model = gp.Model(m, equations=m.getEquations(), problem=gp.Problem.LP, sense=gp.Sense.MAX, objective=z)
    model.solve(solver="conopt", solver_options={"rtmaxv": "1.e12"})

    
For all possible solver options, please check the corresponding `solver manual <https://www.gams.com/latest/docs/S_MAIN.html>`_.

Solver options can also be created with :meth:`gamspy.Container.writeSolverOptions`: ::

    import gamspy as gp

    m = gp.Container()
    ...
    ...
    ...
    your model definition goes here
    ...
    ...
    ...
    m.writeSolverOptions(solver="nlpec", solver_options={"testTol": 1e-006})
    model.solve(solver="reshop", options=Options(mcp="nlpec"), solver_options={"subsolveropt": 1})

In this example, :meth:`gamspy.Container.writeSolverOptions` would create solver options for the `nlpec` solver. 

Execution Backends
==================
GAMSPy allows you to solve models locally or on cloud platforms.

Asynchronous Solve
------------------

By default, :meth:`solve <gamspy.Model.solve>` blocks until the solver is done.
:meth:`solveAsync <gamspy.Model.solveAsync>` submits the solve instead: the model instance is
generated with the current data and handed to the backend, and ``solveAsync`` returns a
:class:`SolveHandle <gamspy.SolveHandle>` immediately while the solve runs in the background.
You can continue working in Python and submit more solves — of other models or of the same model
with modified data — so that many solves are in flight at once. The solution of each submitted
instance is collected with :meth:`SolveHandle.wait <gamspy.SolveHandle.wait>`, which blocks until
that solve is done, loads its solution into the model and returns the solve summary. ::

    import gamspy as gp

    m = gp.Container()
    ...

    # Solve one scenario per capacity, all in parallel.
    handles = {}
    for capacity in [300, 350, 400]:
        a["seattle"] = capacity
        handles[capacity] = transport.solveAsync()

    results = {}
    for capacity, handle in handles.items():
        handle.wait()
        # Collecting the next handle overwrites the records, so copy what you need now.
        results[capacity] = (transport.objective_value, x.records.copy())

``wait`` accepts an optional ``timeout`` (in seconds) and raises a ``TimeoutError`` if the solve
is not done in time; the solve keeps running in the background and ``wait`` can be called again
later. A timeout of ``0`` checks the status without waiting. To collect solutions in completion
order instead of submission order, poll :meth:`SolveHandle.isReady <gamspy.SolveHandle.isReady>`,
which returns ``True`` once the solve is done (i.e. ``wait`` would not block). ``wait`` also takes
``options``: the solver log is written to their ``log_file``, appended if ``append_to_log_file``
is set.

``solveAsync`` takes the same ``backend`` and ``client`` arguments as ``solve``, so the same code
runs against any backend — only where the solve happens differs:

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - Backend
     - Runs on
     - Handle
   * - ``local``
     - `GAMS grid facility <https://gams.com/latest/docs/UG_GridComputing.html>`_, i.e. solver
       processes on your machine
     - Tied to the Container's GAMS process, so it cannot outlive it. ``isReady`` runs a small
       GAMS job, so avoid polling it in a tight loop. With ``report_solution=1``, ``wait`` appends
       the solution listing to the ``listing_file`` of the submission.
   * - ``engine``
     - GAMS Engine, see :ref:`below <engine_backend>`
     - Carries the job ``token``, also available in ``client.tokens``.
   * - ``neos``
     - NEOS Server, see :ref:`below <neos_backend>`
     - Carries ``job_number`` and ``job_password``, also available in ``client.jobs``.

.. note::

    Collecting a solution overwrites the model attributes and the symbol records of the previous
    collection (or of an intermediate blocking solve) — read the records you need between
    collections.

Solving Locally
---------------

By default, models are solved locally (on your machine).

.. _engine_backend:

Solving with GAMS Engine
------------------------

Synchronous Solve
~~~~~~~~~~~~~~~~~

In order to send your model to be solved with `GAMS Engine <https://www.gams.com/sales/engine_facts/>`_, 
you need to define the GAMS Engine configuration.
This can be done by importing ``EngineClient`` and creating an instance. The user can then pass this instance to the 
:meth:`solve <gamspy.Model.solve>` method and specify the backend as ``engine``. ::

    import gamspy as gp

    m = gp.Container()
    z = gp.Variable(m, description="objective variable")
    e1 = gp.Equation(m)
    e1[...] = ... # definition of the equation
    e2 = gp.Equation(m)
    e2[...] = ... # definition of the equation
    
    model = gp.Model(m, equations=[e1, e2], problem=gp.Problem.LP, sense=gp.Sense.MAX, objective=z)

    client = gp.EngineClient(
        host=os.environ["ENGINE_URL"],
        username=os.environ["ENGINE_USER"],
        password=os.environ["ENGINE_PASSWORD"],
        namespace=os.environ["ENGINE_NAMESPACE"],
    )
    model.solve(solver="conopt", backend="engine", client=client)


Asynchronous Solve
~~~~~~~~~~~~~~~~~~

If you just want to send your jobs to GAMS Engine without blocking until the results are received,
use :meth:`solveAsync <gamspy.Model.solveAsync>` with the ``engine`` backend. Each submission
returns a handle that collects the solution into your model. Tokens of the submitted jobs are
also stored in `client.tokens` ::

    client = gp.EngineClient(
        host=os.environ["ENGINE_URL"],
        username=os.environ["ENGINE_USER"],
        password=os.environ["ENGINE_PASSWORD"],
        namespace=os.environ["ENGINE_NAMESPACE"],
    )

    handles = []
    for _ in range(3):
        ... # changes in your model
        handles.append(model.solveAsync(backend="engine", client=client))

    print(client.tokens) # This prints all tokens for the submitted jobs

    for handle in handles:
        summary = handle.wait()
        # Collecting the next handle overwrites the records, so copy what you need now.
        ...

The job keeps running on the server independently of your Python process, so ``handle.token`` can
also be used with the ``client.job`` endpoints directly. ``client.tokens`` only lives as long as the
Python process; the jobs submitted earlier can be listed with ``client.job.list_jobs()``, and a
pending or running job can be cancelled with ``client.job.cancel(token)``. For example, to download
the results of a job that was submitted in an earlier session: ::

    token = client.tokens[-1]
    client.job.get_results(token, working_directory="out_dir")

The results would be downloaded to the given working directory. The downloaded GDX file will have the same name with :meth:`gdxOutputPath <gamspy.Container.gdxOutputPath>`.
Then, if one wants to read the results, they can simply create a new Container and read the results from the downloaded GDX
file: ::

    gdx_out_path = os.path.join("out_dir", os.path.basename(m.gdxOutputPath()))
    solution_container = gp.Container(load_from=gdx_out_path)

.. deprecated:: 1.27.0

    Setting ``is_blocking=False`` on ``EngineClient`` and calling ``solve`` is deprecated in
    favour of ``solveAsync``.


.. _neos_backend:

Solving with NEOS Server
------------------------

Synchronous Solve
~~~~~~~~~~~~~~~~~

In order to send your model to be solved to `NEOS Server <https://neos-server.org/neos/>`_, you need to create a NeosClient.
This can be done by importing ``NeosClient`` and creating an instance. The user can then pass this instance to the 
:meth:`solve <gamspy.Model.solve>` method and specify the backend as ``neos``. ::

    import gamspy as gp

    m = gp.Container()
    z = gp.Variable(m, description="objective variable")
    e1 = gp.Equation(m)
    e1[...] = ... # definition of the equation
    e2 = gp.Equation(m)
    e2[...] = ... # definition of the equation

    model = gp.Model(m, equations=[e1, e2], problem=gp.Problem.LP, sense=gp.Sense.MAX, objective=z)

    client = gp.NeosClient(
        email=os.environ["NEOS_EMAIL"],
        username=os.environ["NEOS_USER"],
        password=os.environ["NEOS_PASSWORD"],
    )
    model.solve(backend="neos", client=client)

Providing your username and password is optional for the NEOS Server backend, but it is recommended 
as it allows you to review your models on the `NEOS web client <https://neos-server.org/neos/>`_. The
environment variables can be set in a `.env` file or with `export` statements on the command line. Example 
of running your model on NEOS Server without authentication: ::

    NEOS_EMAIL=<your_email> python <your_script>

If one wants to investigate the results later on NEOS Server web client, they can provide the username
and password in the same way: ::

    NEOS_EMAIL=<your_email> NEOS_USER=<your_username> NEOS_PASSWORD=<your_password> python <your_script>

Alternatively, the output of NEOS can be redirected to a file by specifying the output stream: ::

    model.solve(backend="neos", client=client, output=sys.stdout)

.. note::
    NEOS Server backend does not support loadpoint option and external equations at the moment.

Asynchronous Solve
~~~~~~~~~~~~~~~~~~

If you just want to send your jobs to NEOS server without blocking until the results are received,
use :meth:`solveAsync <gamspy.Model.solveAsync>` with the ``neos`` backend. Each submission returns
a handle that collects the solution into your model. All submitted jobs are also stored in
`client.jobs` in case you want to reach to the job numbers and job passwords you already sent to
the server. ::

    client = gp.NeosClient(
        email=os.environ["NEOS_EMAIL"],
        username=os.environ["NEOS_USER"],
        password=os.environ["NEOS_PASSWORD"],
    )

    handles = []
    for _ in range(3):
        ... # changes in your model
        handles.append(model.solveAsync(backend="neos", client=client))

    print(client.jobs) # This prints all job numbers and job passwords as a list of tuples

    for handle in handles:
        summary = handle.wait()
        # Collecting the next handle overwrites the records, so copy what you need now.
        ...

The job keeps running on the server independently of your Python process, so
``handle.job_number`` and ``handle.job_password`` can also be used with the client directly — for
example to download the results of a job that was submitted in an earlier session: ::

    job_number, job_password = client.jobs[-1]
    client.get_final_results(job_number, job_password)
    client.download_output(job_number, job_password, working_directory="my_out_directory")

The results would be downloaded to the given working directory. The downloaded gdx file will always have the name "output.gdx".
Then, if one wants to read the results, they can simply create a new Container and read the results from the downloaded gdx
file: ::

    solution_container = gp.Container(load_from="my_out_directory/output.gdx")

.. deprecated:: 1.27.0

    Setting ``is_blocking=False`` on ``NeosClient`` and calling ``solve`` is deprecated in favour
    of ``solveAsync``.


The terms of use for NEOS can be found here: `Terms of use <https://neos-server.org/neos/termofuse.html>`_.


Model Attributes
================

Models have attributes that store a variety of information, including

* information about the results of solving a model, the results of a solve, and the model's solution,
* information about certain features to be used by GAMSPy or the solver,
* information passed to GAMSPy or the solver specifying various settings that are also available as option.

====================== ===========================
Model Attribute        Description
====================== ===========================
num_domain_violations  Number of domain violations
algorithm_time         Solver-dependent timing information
total_solve_time       Elapsed time it took to execute a solve statement in total
total_solver_time      Elapsed time taken by the solver only
num_iterations         Number of iterations used
marginals              Indicator for marginals present
max_infeasibility      Maximum of infeasibilities
mean_infeasibility     Mean of infeasibilities
status                 Integer number that indicates the model status
num_nodes_used         Number of nodes used by the MIP solver
solve_number           Number of the last solve
num_dependencies       Number of dependencies in a CNS model
num_discrete_variables Number of discrete variables
num_equations          Number of equations
num_infeasibilities    Number of infeasibilities
num_nonlinear_insts    Number of nonlinear instructions
num_nonlinear_zeros    Number of nonlinear nonzeros
num_nonoptimalities    Number of nonoptimalities
num_nonzeros           Number of nonzero entries in the model coefficient matrix
num_mcp_redefinitions  Number of MCP redefinitions
num_variables          Number of variables
num_bound_projections  Number of bound projections during model generation
objective_estimation   Estimate of the best possible solution for a mixed-integer model
objective_value        Objective function value
used_model_type        Integer number that indicates the used model type
model_generation_time  Time GAMS took to generate the model in wall-clock seconds
solve_model_time       Time the solver used to solve the model in seconds
sum_infeasibilities    Sum of infeasibilities
solve_status           Indicates the solver termination condition
solver_version         Solver version
====================== ===========================

.. _inspecting_model_instance:

Inspecting The Model Instance
=============================

A GAMSPy model is written algebraically, e.g. ``supply[i] = Sum(j, x[i, j]) <= a[i]``. Before a solver can work on it,
GAMS generates the *model instance* (see :ref:`whatisgamspy`): every indexed equation and variable is expanded into
scalar rows and columns, sums are unrolled, conditions are evaluated, and the parameters are replaced by their current values.
:meth:`getModelInstance <gamspy.Model.getModelInstance>` generates this instance without solving it and returns it as a
:meth:`ModelInstance <gamspy.ModelInstance>` that holds pandas DataFrames.

It answers questions such as "did my condition remove the rows I expected?", "does this new bound actually reach the model?",
or "what changed in the model after I updated the data?", without reading a listing file or calling a solver. The tabular
format also makes it easy to inspect programmatically, for example by scripts or by AI coding assistants.

Take the transport model with two plants ``i`` and three markets ``j``: ::

    import gamspy as gp

    m = gp.Container()
    i = gp.Set(m, "i", records=["seattle", "san-diego"])
    j = gp.Set(m, "j", records=["new-york", "chicago", "topeka"])
    a = gp.Parameter(m, "a", domain=i, records=[["seattle", 350], ["san-diego", 600]])
    b = gp.Parameter(m, "b", domain=j, records=[["new-york", 325], ["chicago", 300], ["topeka", 275]])
    c = gp.Parameter(m, "c", domain=[i, j], records=[
        ["seattle", "new-york", 0.225], ["seattle", "chicago", 0.153], ["seattle", "topeka", 0.162],
        ["san-diego", "new-york", 0.225], ["san-diego", "chicago", 0.162], ["san-diego", "topeka", 0.126],
    ])
    x = gp.Variable(m, "x", domain=[i, j], type="positive")
    supply = gp.Equation(m, "supply", domain=i)
    demand = gp.Equation(m, "demand", domain=j)
    supply[i] = gp.Sum(j, x[i, j]) <= a[i]
    demand[j] = gp.Sum(i, x[i, j]) >= b[j]
    transport = gp.Model(
        m,
        "transport",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum((i, j), c[i, j] * x[i, j]),
    )

    instance = transport.getModelInstance()

::

    In [1]: instance
    Out[1]: ModelInstance(equations=6, variables=7, nonzeros=19)

    In [2]: instance.equations
    Out[2]:
                      name type    rhs  nonlinear               symbol  level  marginal
    0      supply(seattle)  =L=  350.0      False               supply    0.0       0.0
    1    supply(san-diego)  =L=  600.0      False               supply    0.0       0.0
    2     demand(new-york)  =G=  325.0      False               demand    0.0       0.0
    3      demand(chicago)  =G=  300.0      False               demand    0.0       0.0
    4       demand(topeka)  =G=  275.0      False               demand    0.0       0.0
    5  transport_objective  =E=    0.0      False  transport_objective    0.0       0.0

    In [3]: instance.variables
    Out[3]:
                               name        type  lower  upper  level  marginal                        symbol
    0           x(seattle,new-york)  continuous    0.0    inf    0.0       0.0                             x
    1            x(seattle,chicago)  continuous    0.0    inf    0.0       0.0                             x
    2             x(seattle,topeka)  continuous    0.0    inf    0.0       0.0                             x
    3         x(san-diego,new-york)  continuous    0.0    inf    0.0       0.0                             x
    4          x(san-diego,chicago)  continuous    0.0    inf    0.0       0.0                             x
    5           x(san-diego,topeka)  continuous    0.0    inf    0.0       0.0                             x
    6  transport_objective_variable  continuous   -inf    inf    0.0       0.0  transport_objective_variable

    In [4]: instance.jacobian[instance.jacobian.equation == "demand(chicago)"]
    Out[4]:
              equation              variable  coefficient  nonlinear  equation_index  variable_index
    8  demand(chicago)    x(seattle,chicago)          1.0      False               3               1
    9  demand(chicago)  x(san-diego,chicago)          1.0      False               3               4

The DataFrames contain the following columns:

=============== ==================================================================================================
DataFrame       Columns
=============== ==================================================================================================
``equations``   ``name``, ``type`` (``=E=``, ``=G=``, ``=L=``, ``=N=``, ``=X=``, ``=C=``, ``=B=``), ``rhs``,
                ``nonlinear``, which is ``True`` if the row has at least one nonlinear term, ``symbol``,
                ``level``, which is the value of the left-hand side at the current levels of the variables, and
                ``marginal``.
``variables``   ``name``, ``type`` (``continuous``, ``binary``, ``integer``, ``sos1``, ``sos2``, ``semicont``,
                ``semiint``), ``lower``, ``upper``, ``level``, ``marginal``, and ``symbol``.
``jacobian``    One row per nonzero coefficient: ``equation``, ``variable``, ``coefficient``, ``nonlinear``,
                ``equation_index``, and ``variable_index``. The indices are positions in ``equations`` and
                ``variables``.
``objective``   One row per variable of the objective function: ``variable``, ``coefficient``, ``nonlinear``, and
                ``variable_index``.
``indicators``  One row per native indicator constraint: ``equation``, ``variable``, and ``value``. The equation
                is enforced only when the binary ``variable`` equals ``value``.
``matches``     One row per equation that is matched to a variable in an MCP or MPEC model: ``equation``,
                ``variable``, ``equation_index``, and ``variable_index``.
=============== ==================================================================================================

The model instance reflects the data at the time of the call. For example, to check that a new bound reaches the model: ::

    In [5]: x.up["seattle", "chicago"] = 0

    In [6]: variables = transport.getModelInstance().variables

    In [7]: variables[variables.name == "x(seattle,chicago)"]
    Out[7]:
                     name        type  lower  upper  level  marginal symbol
    1  x(seattle,chicago)  continuous    0.0    0.0    0.0       0.0      x

Since the instance is plain pandas, two instances can be compared with the usual pandas tools. The following
example shows which right-hand sides change if the demand in Chicago drops to zero: ::

    In [8]: before = transport.getModelInstance()

    In [9]: b["chicago"] = 0

    In [10]: after = transport.getModelInstance()

    In [11]: diff = before.equations.merge(after.equations, on="name", suffixes=("_before", "_after"))

    In [12]: diff.loc[diff.rhs_before != diff.rhs_after, ["name", "rhs_before", "rhs_after"]]
    Out[12]:
                  name  rhs_before  rhs_after
    3  demand(chicago)       300.0        0.0

Things to keep in mind when reading a model instance:

- If the objective is an expression or a variable that is not free, GAMSPy adds an objective equation and an objective variable to the model, so they appear
  in the instance as well. :meth:`ModelInstance.objective_variable <gamspy.ModelInstance>` holds the name of the objective
  variable. For models without an objective, such as MCP or CNS, it is ``None``.
- ``objective`` expresses the objective without the objective variable, and ``sense`` is its optimization sense. The objective
  variable is substituted only if it is free and appears linearly in exactly one equation, which is an equality. Otherwise,
  e.g. in a minimax model with ``z >= ...`` equations, ``objective`` holds only that variable with the coefficient ``1``. Constant
  terms are not included. If ``objective`` is empty, ``sense`` is ``None``.
- Levels outside of the bounds of a variable are projected onto the bounds in the instance, except for semicontinuous variables.
  The records of the variable do not change.
- With ``Options(enable_scaling=True)``, the instance is scaled with the ``scale`` attributes of the variables and equations.
- For each :meth:`native indicator constraint <gamspy.formulations.indicator>`, GAMSPy adds an equation that makes GAMS generate the
  binary variable. It always holds and is not part of the instance, but :attr:`num_equations <gamspy.Model.num_equations>` counts it.
- Positive, negative, and free variables are all ``continuous`` in the instance. They differ only in their ``lower`` and ``upper`` bounds.
- A variable appears in the instance only if it appears in at least one generated equation, and an equation row is generated
  only for the domain elements that pass its conditions.
- For a nonlinear term, ``coefficient`` is the derivative evaluated at the current levels of the variables, and ``nonlinear``
  is ``True``. For example, with ``y.l = 3`` the equation ``sqr(y) + y >= 4`` gives a coefficient of ``7`` (``2 * 3 + 1``) for ``y``.
  The nonlinear expression itself is not part of the instance. Use :meth:`convert <gamspy.Model.convert>` with
  :meth:`FileFormat.GAMS <gamspy.FileFormat>` to see it in scalar form.
- Generating the instance takes about as long as the generation step of a :meth:`solve <gamspy.Model.solve>`, so for large
  models it is not free. It is only available for the local backend.
- GAMS evaluates the equations at the current levels to generate the instance. If this is not possible, e.g. for the logarithm of a
  variable with the level ``0``, a :meth:`GamspyException <gamspy.exceptions.GamspyException>` lists the functions and the indexed
  equations that failed. Change the levels, or add bounds such as ``x.lo[i] = 1e-3`` that keep the variables in the domain of the function.

Inspecting A Solution
---------------------

After a solve, the instance contains the levels and the marginals of the solution, so you can examine it together with the
coefficients. ``status`` is the status of the last solve of the model. With the original data of the transport model: ::

    In [13]: summary = transport.solve()

    In [14]: instance = transport.getModelInstance()

    In [15]: instance.status
    Out[15]: <ModelStatus.OptimalGlobal: 1>

    In [16]: instance.equations[["name", "type", "rhs", "level", "marginal"]]
    Out[16]:
                      name type    rhs  level  marginal
    0      supply(seattle)  =L=  350.0  350.0     0.000
    1    supply(san-diego)  =L=  600.0  550.0     0.000
    2     demand(new-york)  =G=  325.0  325.0     0.225
    3      demand(chicago)  =G=  300.0  300.0     0.153
    4       demand(topeka)  =G=  275.0  275.0     0.126
    5  transport_objective  =E=    0.0    0.0    -1.000

- The marginal of an equation is the change of the objective per unit increase of its right-hand side. At an optimal solution, the
  marginals of ``=G=`` equations are nonnegative and those of ``=L=`` equations are nonpositive if the model is minimized. The signs are
  reversed if it is maximized. The marginal of a variable is its reduced cost.
- In MCP models, the marginal of an equation is the level of its matched variable. ``matches`` contains the pairs of the ``matches``
  argument of the model. Equations that GAMS matches implicitly to free variables are not included.
- Many solvers do not return marginals for models with discrete variables. In this case, the marginals are ``NaN``.
- The levels and the marginals are the current values of the variables and equations. They do not belong to the solution of the
  model anymore if you change them, or if you solve another model that contains the same symbols. ``status`` does not change in these cases.

Coefficient Statistics
----------------------

Coefficients that differ by many orders of magnitude are a common cause of slow solves, wrong infeasible statuses, and solutions
that violate the constraints. :meth:`ModelInstance.statistics <gamspy.ModelInstance.statistics>` summarizes the size of the
instance and its coefficient ranges before you hand the model to a solver. Let us go back to the original data and extend the
model with a decision to open a plant, using a big-M constraint: ::

    y = gp.Variable(m, "y", domain=i, type="binary")
    link = gp.Equation(m, "link", domain=i)
    link[i] = gp.Sum(j, x[i, j]) <= 1e7 * y[i]
    transport = gp.Model(
        m,
        "transport_open",
        equations=[supply, demand, link],
        problem="MIP",
        sense="min",
        objective=gp.Sum((i, j), c[i, j] * x[i, j]) + gp.Sum(i, 50 * y[i]),
    )

    statistics = transport.getModelInstance().statistics()

::

    In [17]: statistics
    Out[17]:
    ModelStatistics
      Equations        7 (0 nonlinear)
      Variables        8 (2 discrete, 0 fixed, 0 free)
      Nonzeros         20 (0 nonlinear)
      Objective        8 nonzeros (0 nonlinear)
      Matrix range     [1e+00, 1e+07]
      Objective range  [1e-01, 5e+01]
      RHS range        [3e+02, 6e+02]
      Bounds range     [1e+00, 1e+00]
      Row scale range  [3e+02, 1e+07]

The matrix range spans seven orders of magnitude. ``statistics.symbols`` shows which part of the model is responsible: ::

    In [18]: statistics.symbols
    Out[18]:
                       count  positive  negative         min         max  ratio
    equation variable
    supply   x             6         6         0         1.0         1.0    1.0
    demand   x             6         6         0         1.0         1.0    1.0
    link     x             6         6         0         1.0         1.0    1.0
             y             2         0         2  10000000.0  10000000.0    1.0

The capacity of a plant is a sufficient big-M, which brings the range down to three orders of magnitude: ::

    In [19]: link[i] = gp.Sum(j, x[i, j]) <= a[i] * y[i]

    In [20]: transport.getModelInstance().statistics().ranges
    Out[20]:
               count      min    max       ratio
    matrix        20    1.000  600.0  600.000000
    objective      8    0.126   50.0  396.825397
    rhs            5  275.000  600.0    2.181818
    bounds         2    1.000    1.0    1.000000
    row_scale      7  275.000  600.0    2.181818

To find individual rows and columns, sort ``statistics.equations`` or ``statistics.variables``, for example with
``statistics.equations.nlargest(5, "ratio")``. Their index matches the index of ``equations`` and ``variables`` in the instance.

- All ranges are computed over absolute values and skip zeros and infinities.
- The equation that defines the objective is reported as the objective and not as an equation if the objective variable can be
  substituted.
- Coefficients of nonlinear entries are left out of the ranges since they change with the levels of the variables. Use
  ``statistics(include_nonlinear=True)`` to include them. A ``count`` of zero in ``statistics.symbols`` means that all entries are
  nonlinear or zero.
- The row scale of an equation is the largest of its absolute right-hand side and its absolute coefficients, each multiplied by
  ``max(1, abs(level))`` of the variable. Nonlinear entries are always included. It shows how large the terms of an equation are at the
  current levels, so it is most useful after a solve: an absolute feasibility tolerance of ``1e-6`` is hard to satisfy if the terms are
  around ``1e10``.

Converting A Model To A Scalar Format
=====================================
:meth:`gamspy.Model.convert` transforms a GAMSPy model instance into a scalar model where all confidential information 
has been removed or into formats used by other modeling and solution systems. It is designed to achieve the following goals:

- Permit users to convert a confidential model into GAMS scalar format so that any idenifiable structure is removed. It can then be passed on to others for investigation without confidentiality being lost.
- A way of sharing a model instance created by GAMSPy for use with other modeling systems or solvers.

For example, you can convert your GAMSPy model into a scalar GAMS model as follows: ::

    import gamspy as gp

    m = gp.Container()
    ... # Definition of your model
    model = gp.Model(m, equations=m.getEquations(), problem="LP", sense="MAX", objective=z)
    model.convert(path="path_to_the_directory", file_format=gp.FileFormat.GAMS, options=gp.ConvertOptions(Width=50))

The `path` parameter specifies the directory where the converted model will be saved. 
The :meth:`file_format <gamspy.FileFormat>` parameter specifies the format of the converted model. 
The `options` parameter specifies the options for the conversion. See :meth:`gamspy.ConvertOptions` 
for all available conversion options.


Exporting Model To LaTeX
========================
GAMSPy models can be exported to a `.tex` file in LaTeX format by using the :meth:`toLatex <gamspy.Model.toLatex>` function of the model.
The generated `.tex` file can be automatically compiled into a PDF file by using ``xelatex`` ::

    import gamspy as gp

    m = gp.Container()
    ... # Definition of your model    
    model = gp.Model(m, equations=m.getEquations(), problem=gp.Problem.LP, sense=gp.Sense.MAX, objective=z)
    model.toLatex(path=<latex_path>, generate_pdf=True)

.. note::
    CMU Serif font must be installed in your machine to see Greek letters in your pdf document.

.. note::
    To generate a PDF file from a `.tex` file, you must install `xelatex` on your system and add it to your `PATH`. 
    The :meth:`toLatex <gamspy.Model.toLatex>` function uses the *names* of the GAMSPy symbols. If names are not
    supplied, GAMSPy invents (ugly) names which would show up in the LaTeX source. So for this feature to be useful
    the GAMSPy set, parameter, variable, and equations should be specified with a name.

GAMSPy also supports renaming symbols for LaTeX output in the :meth:`toLatex <gamspy.Model.toLatex>` function. This can be done by providing a dictionary
mapping the GAMSPy symbol names to LaTeX names. For example: ::

    import gamspy as gp

    m = gp.Container()
    ... # Definition of your model
    variance = gp.Variable(m)
    model = gp.Model(m, equations=m.getEquations(), problem=gp.Problem.LP, sense=gp.Sense.MAX, objective=variance)
    
    rename = {"variance": r"\ensuremath{\sigma}"}
    
    model.toLatex(path=<latex_path>, rename=rename) 

Latex representation of the individual equation definitions can be retrieved with :meth:`equation.latexRepr <gamspy.Equation.latexRepr>`. 
For example: ::

    import gamspy as gp

    m = gp.Container()
    i = gp.Set(m)
    v = gp.Variable(m, domain=i)
    e = gp.Equation(m, domain=i)
    e[i] = v[i] >= 5
    print(e.latexRepr())
    
This would result in: ::

    $
    v_{i} \geq 5\quad \forall i
    $

The separator before the domain (also a ``separator`` argument of :meth:`toLatex <gamspy.Model.toLatex>`)
and the delimiters can be changed, e.g. for Quarto or Markdown: ::

    print(e.latexRepr(separator=r"\hspace{1cm}", delimiters=("$$", "$$")))

The whole model can be exported to Markdown with LaTeX math (e.g. for Quarto or Jupyter) with
:meth:`toMarkdown <gamspy.Model.toMarkdown>`. It takes the same arguments as :meth:`toUnicode <gamspy.Model.toUnicode>`
plus ``separator``, and writes a `.md` file if a path is given. ::

    print(transport.toMarkdown(rename={"x": r"\xi"}))

Exporting Model To Unicode
==========================
To inspect a model in a terminal, a notebook, or a log file without compiling LaTeX, the model can be
represented in mathematical notation with Unicode characters by using the :meth:`toUnicode <gamspy.Model.toUnicode>`
function of the model. It returns the same contents as :meth:`toLatex <gamspy.Model.toLatex>` as a string: the symbols
of the model with their descriptions, the objective, the equation definitions, and the domains of the variables.
For the transportation model in the :doc:`quick start guide <../notebooks/trnsport>`: ::

    print(transport.toUnicode())

This would result in: ::

    Sets
      i[*]  plants
      j[*]  markets

    Parameters
      a[i]    supply of commodity at plant i (in cases)
      b[j]    demand for commodity at market j (in cases)
      c[i,j]  cost per unit of shipment between plant i and market j

    Variables
      x[i,j]  amount of commodity to ship from plant i to market j

    Equations
      supply[i]  observe supply limit at plant i
      demand[j]  satisfy demand at market j

    Model Definition
      min ∑(i,j) c[i,j] · x[i,j]
      s.t.
        supply[i]: ∑(j) x[i,j] ≤ a[i]  ∀ i
        demand[j]: ∑(i) x[i,j] ≥ b[j]  ∀ j
        x[i,j] ≥ 0  ∀ i,j

If a path is given, the representation is also written to a `.txt` file under the given directory, and symbols can
be renamed just like in :meth:`toLatex <gamspy.Model.toLatex>`: ::

    transport.toUnicode(path=<unicode_path>, rename={"x": "ξ"})

The representation of the individual equation definitions and expressions can be retrieved with
:meth:`equation.unicodeRepr <gamspy.Equation.unicodeRepr>`. Like ``latexRepr``, ``unicodeRepr`` is
available on symbols, expressions, and operations such as :meth:`Sum <gamspy.Sum.unicodeRepr>`. For example: ::

    import gamspy as gp

    m = gp.Container()
    i = gp.Set(m, "i", records=["seattle", "san-diego"])
    j = gp.Set(m, "j", records=["new-york", "chicago", "topeka"])
    a = gp.Parameter(m, "a", domain=i)
    x = gp.Variable(m, "x", domain=[i, j])
    supply = gp.Equation(m, "supply", domain=i)
    supply[i].where[a[i] > 0] = gp.Sum(j, x[i, j]) <= a[i]
    print(supply.unicodeRepr())

This would result in: ::

    ∑(j) x[i,j] ≤ a[i]  ∀ i | a[i] > 0

Since Unicode has subscript forms for only a few letters, indices are written in brackets and attributes
such as the level of a variable are written as ``x.l[i]``. Integer exponents are written as superscripts
(``x[i]²``) and other exponents with a caret (``x[i]^a[i]``).

.. note::
    Printing Unicode characters requires an output encoding that supports them, such as UTF-8. Most
    modern terminals use UTF-8 by default. On Windows, the encoding of redirected output can be set
    to UTF-8 with the ``PYTHONIOENCODING=utf-8`` environment variable.

Matches for MCP Models
======================

Mixed Complementarity Problem (MCP) models can be defined as pair-wise complementarities between
variables and equations. The ``Model`` class accepts these pair-wise complementarities via the `matches`
argument in its constructor. ::

    p = gp.Variable(m, type=gp.VariableType.POSITIVE, domain=c)
    y = gp.Variable(m, type=gp.VariableType.POSITIVE, domain=s)
    i = gp.Variable(m, type=gp.VariableType.POSITIVE, domain=h)

    mkt = gp.Equation(m, domain=c)
    profit = gp.Equation(m, domain=s)
    income = gp.Equation(m, domain=h)

    mkt[c] = gp.Sum(s, a[c, s] * y[s]) + gp.Sum(h, e[c, h]) >= 
             gp.Sum(h.where[esub[h] != 1],
                    (i[h] / gp.Sum(cc, alpha[cc, h] * p[cc] ** (1 - esub[h])))
                  * alpha[c, h]
                  * (1 / p[c]) ** esub[h],
                ) + gp.Sum(h.where[esub[h] == 1], i[h] * alpha[c, h] / p[c])
    profit[s] = -gp.Sum(c, a[c, s] * p[c]) >= 0
    income[h] = i[h] >= gp.Sum(c, p[c] * e[c, h])

    hansen = gp.Model(
        m,
        problem=gp.Problem.MCP,
        matches={mkt: p, profit: y, income: i},
    )

You do not need to include equations already provided in `matches` in the `equations` argument.

In addition to this explicit equation, variable matching, some alternative matching constructs with more flexibility are also supported.

**Equation sequence syntax:** ::

    model = gp.Model(m, problem=gp.Problem.MCP, matches={(e1, e2, e3) : v})

This syntax requires that each equation in the sequence be conformant with ``v`` 
(i.e. each equation has the same domain with the variable) and that the 
set of tuples defining each equation be disjoint. For each column of ``v``, 
at most one of ``e1`` or ``e2`` or ``e3`` will have a matching row. This is 
useful when a variable contains columns of different kinds, e.g. prices for 
both tradable and non-tradable commodities whose equilibrium conditions are 
best expressed in different equations.

**Variable sequence syntax:** ::

    model = gp.Model(m, problem=gp.Problem.MCP, matches={e : (v1, v2, v3)})

This construct requires that each variable in the variable sequence be conformant with `e`. 
This points to the exclusive-or relationship among the non-fixed variables involved in a match. 
For each row of ``e``, at most one of the matching columns in ``v1`` or ``v2`` or ``v3`` is 
allowed to be non-fixed. The fixed columns in the match are ignored by the solver, and the row 
is paired with the one non-fixed column. If all the columns are fixed, this effectively drops the 
row from the model, just as would happen with a fixed column in the simple match ``e.v``. If no 
columns exist to match a row of ``e``, this is an error. This construct is useful when a system 
has too many degrees of freedom if all the variables in question are left endogenous: by fixing 
some variables (i.e. making them exogenous) we arrive at a square system.

More background information on MCP models can be found `here <https://www.gams.com/latest/docs/UG_ModelSolve.html#UG_ModelSolve_ModelClassificationOfModels_MCP>`_.
An example MCP model can be found in the model library: `HANSMCP <https://github.com/GAMS-dev/gamspy/blob/master/tests/integration/models/hansmcp.py>`_.

Limiting Domain for Variables
=============================

It is possible to limit the domain of variables used in a model in the `Model` constructor. This allows to restrict the 
generation of blocks of variables in a single place instead of using, e.g., `where` statements at every place where 
this variable block is used in equations. 

The following examples are based on the `transportation model <https://github.com/GAMS-dev/gamspy-examples/blob/master/models/trnsport/trnsport.py>`_. 
To limit the transportation network in that model to certain links (e.g. because some are blocked because of some reason) one could introduce a subset 
of the possible links and use that with `where` conditions (equation `supply`) or indexing a subset (equation `demand`) in the equations like this:

.. code-block:: python

    import gamspy as gp

    # Define symbols here
    ...

    # Initialize whole network as free
    free_links = gp.Set(
        m, domain=[i,j], description="usable links in the network", 
        records=i.toList() + j.toList()
    )
    cost[...] = z == gp.Sum((i,j), (c[i,j] * x[i,j]).where[free_links[i,j]])
    supply[i] = gp.Sum(j, x[i,j].where[free_links[i,j]]) <= a[i] 
    demand[j] = gp.Sum(free_links[i,j], x[i,j]) >= b[j]

    # Block a particular link
    free_links['san-diego','topeka'] = False

    transport = gp.Model(
        m, equations=m.getEquations(), problem="LP", 
        sense="MIN", objective=z
    )
    transport.solve()

Instead of adding the `where` condition or index subset to each appearance of x in the model, one could simply add a domain restriction 
for that variable to the model statement directly by specifying a variable and the set that limits its domain. Using 
this approach, the previous example looks like the following:

.. code-block:: python

    import gamspy as gp

    # Define symbols here
    ...

    # Initialize whole network as free
    free_links = gp.Set(
        m, domain=[i,j], description="usable links in the network", 
        records=i.toList() + j.toList()
    )
    cost[...] = z == gp.Sum((i,j), c[i,j] * x[i,j])
    supply[i] = gp.Sum(j, x[i,j]) <= a[i] 
    demand[j] = gp.Sum(i, x[i,j]) >= b[j]

    # Block a particular link
    free_links['san-diego','topeka'] = False

    transport = gp.Model(
        m, limited_variables=[x[free_links]], equations=m.getEquations(), 
        problem="LP", sense="MIN", objective=z
    )
    transport.solve()
