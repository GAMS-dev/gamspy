.. _multi_objective:

.. meta::
   :description: Multi-objective optimization in GAMSPy with MultiObjectiveModel, the payoff table, AUGMECON2 and Random Weighting
   :keywords: Multi-objective, MOO, Pareto, Pareto front, AUGMECON2, epsilon-constraint, random weighting, payoff table, GAMSPy, gamspy, GAMS, gams

****************************
Multi-Objective Optimization
****************************

Introduction
============

In multi-objective optimization (MOO) there is more than one objective function and there
is no single optimal solution that simultaneously optimizes all the objective functions.
In MOO the concept of optimality is replaced by *Pareto* efficiency or optimality. Pareto
efficient (or optimal, nondominated, etc.) solutions are solutions that cannot be improved
in one objective without deteriorating in at least one of the other objectives. The
mathematical definition of an efficient solution is the following:

Without loss of generality assume that all objective functions :math:`f_k` with
:math:`k=1,...,p` are for minimization. A feasible solution :math:`x` of a MOO problem is
(strongly) efficient if there is no feasible solution :math:`x'` such as
:math:`f_k(x') \leq f_k(x)` for :math:`k=1,...,p` with at least one strict inequality. A
feasible solution :math:`x` is weakly efficient if there is no feasible solution
:math:`x'` such as :math:`f_k(x') < f_k(x)` for :math:`k=1,...,p`.

In case of a non-convex feasible objective and decision space (e.g. MIP), the set of
efficient solutions can be further partitioned into supported and non-supported efficient
solutions. Supported efficient solutions are optimal solutions of the weighted sum single
objective problem for any non-negative weights (corner solutions of the feasible space).
See the following graph that illustrates the difference between supported and
non-supported efficient solutions:

.. figure:: ../images/moo_supported_nonsupported.png
  :alt: Supported and non-supported efficient solutions in the objective space Z
  :width: 80%
  :align: center

  Supported and non-supported efficient solutions in the objective space Z. Graph taken
  from Li, Chendong & Park, Chulwoo & Pattipati, Krishna & Kleinman, David. (2011).
  Distributed algorithms for biobjective assignment problems. Proceedings of the IEEE
  Conference on Decision and Control. 5893-5898.
  `doi:10.1109/CDC.2011.6161434 <https://doi.org/10.1109/CDC.2011.6161434>`__.

A simple MOO method is *lexicographic optimization*. Lexicographic optimization presumes
that the decision-maker has *lexicographic preferences*, ranking the efficient solutions
to a *lexicographic order* of the objective functions. A lexicographic minimization
problem can be written as:

| :math:`lex` :math:`min` :math:`f_1(x),f_2(x),...,f_p(x)`
| s.t.
| :math:`x \in S`

where :math:`x` is the vector of decision variables, :math:`S` is the feasible region, and
:math:`f_1(x),f_2(x),...,f_p(x)` are the :math:`p` objective functions ordered from the
most to the least important. A lexicographic minimization problem with :math:`p`
objective functions can be solved using a sequence of :math:`p` single-objective
optimization problems as follows:

**For** :math:`i=1,...,p` **do**

- Solve single-objective optimization problem:

  | :math:`min` :math:`z_i`
  | s.t.
  | :math:`f_k(x)=z_k` :math:`\forall k=1,...,i-1`
  | :math:`x \in S`

  where :math:`z_k` are the objective function variables

- Fix the value of objective function variable :math:`z_i` for the following iterations

**End for**

GAMSPy supports this directly via the `Lexicographic`_ method.

The `Payoff`_ method provided by GAMSPy uses lexicographic optimization to calculate a
*payoff* table. The :math:`p \times p` payoff table contains the results of :math:`p`
lexicographic optimizations with orders
:math:`\lbrace f_1(x),f_2(x),...,f_p(x) \rbrace , \lbrace f_2(x),f_3(x),...,f_p(x),f_1(x) \rbrace , ..., \lbrace f_p(x),f_1(x),...,f_{p-1}(x) \rbrace`.
Other MOO methods provided by GAMSPy use the Payoff method to obtain e.g. ranges for the
objectives.

GAMSPy provides a collection of methods to generate Pareto efficient solutions for MOO
models. Most implemented methods are so-called a-posteriori (or generation) methods for
generating Pareto efficient solutions; the Lexicographic method is the exception, since it
returns a single point rather than a Pareto front. After the Pareto efficient set or a
representative subset of the Pareto efficient set has been generated, it is returned to
the user, who then analyses the solutions and selects the most preferred among the
alternatives.

Usage
=====

A multi-objective model is defined with :meth:`MultiObjectiveModel <gamspy.MultiObjectiveModel>`.
It takes the same ``container``, ``equations``, ``problem``, ``name`` and ``description``
arguments as a regular :meth:`Model <gamspy.Model>`. It has no ``sense`` or ``objective``
argument. Instead, ``objectives`` lists one :meth:`Objective <gamspy.Objective>` per
objective function:

.. code-block:: python

    import gamspy as gp

    moo = gp.MultiObjectiveModel(
        container=m,
        objectives=[
            gp.Objective(z_cost, "min", name="cost"),
            gp.Objective(z_co2, "min", name="CO2emission"),
        ],
        equations=[...],
        problem="LP",
    )

    pareto_front = moo.solve(
        method="augmecon2",
        method_options=gp.Augmecon2Options(gridpoints=10),
        moo_options=gp.MultiObjectiveOptions(savepoint=True),
        solver="cplex",
    )

Each :meth:`Objective <gamspy.Objective>` takes:

``expression``
    A **scalar** objective: a variable of any type, an element of an indexed variable
    (e.g. ``z["cost"]``), an expression, an operation (e.g. ``gp.Sum(i, c[i] * x[i])``),
    or a math function (e.g. ``gp.math.sqrt``).
``sense``
    The optimization direction: ``"MIN"`` or ``"MAX"`` (case-insensitive), or the
    corresponding :meth:`Sense <gamspy.Sense>` member.
``name``
    The name of the objective, used as its column label in the results. If it is
    omitted, the name of ``expression`` is used (e.g. ``z("cost")`` for an element of
    an indexed variable) - only possible when ``expression`` is a variable or an element
    of one; ``name`` is required whenever it isn't (an expression, operation, or math
    function). Names must be unique within a
    :meth:`MultiObjectiveModel <gamspy.MultiObjectiveModel>`.

:meth:`MultiObjectiveModel.solve <gamspy.MultiObjectiveModel.solve>` takes:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Argument
     - Description
   * - ``method``
     - The name of the method to use: ``"augmecon2"``, ``"lexicographic"``,
       ``"payoff"``, ``"randomweighting"`` or ``"sandwiching"``.
   * - ``method_options``
     - The options for the chosen method:
       :meth:`Augmecon2Options <gamspy.Augmecon2Options>`,
       :meth:`RandomWeightingOptions <gamspy.RandomWeightingOptions>` or
       :meth:`SandwichingOptions <gamspy.SandwichingOptions>`. If omitted, the method's
       defaults are used. ``"lexicographic"`` and ``"payoff"`` have no options of their
       own.
   * - ``moo_options``
     - :meth:`MultiObjectiveOptions <gamspy.MultiObjectiveOptions>` that apply to all
       methods.
   * - ``solver``
     - The solver for all solves. Default: the default
       solver for the problem type.
   * - ``solver_options``
     - The solver options for all solves. If ``initial_solver_options`` of
       :meth:`MultiObjectiveOptions <gamspy.MultiObjectiveOptions>` is set, the initial
       phase uses it instead.
   * - ``output``
     - Where to write the solver and MOO logs, for example ``sys.stdout``.
       Set ``debug`` of :meth:`MultiObjectiveOptions <gamspy.MultiObjectiveOptions>` for
       detailed MOO logs.

:meth:`solve() <gamspy.MultiObjectiveModel.solve>` returns a
:meth:`MultiObjectiveResult <gamspy.MultiObjectiveResult>`:

* ``pareto_points``: a :class:`pandas.DataFrame` with one column per objective and one
  row per Pareto point, sorted by the first objective from best to worst (ties by the
  second, and so on). For ``"payoff"``, one row per anchor point (see `Payoff`_).
* ``min``/``max``: only for ``"payoff"``.
* ``facets``: only for ``"sandwiching"``. Each facet is a tuple of row
  indices into ``pareto_points`` (see `Sandwiching [Sandwiching]`_).
* ``grid``: only for ``"augmecon2"``. For each objective used as
  a constraint, the right-hand side values of its grid points (see `Augmented Epsilon
  Constraint [AUGMECON2]`_).
* ``savepoints``: only with ``savepoint=True``. The absolute path of the savepoint file of
  each row of ``pareto_points``, in row order.

The following options are available:

.. list-table::
   :header-rows: 1
   :widths: 20 25 55

   * - Method
     - Option
     - Description
   * - All (:meth:`MultiObjectiveOptions <gamspy.MultiObjectiveOptions>`)
     - ``bounds_rel_tol``
     - Relative tolerance for setting the objective bounds/constraints for methods
       AUGMECON2, Lexicographic and Payoff. Methods Lexicographic and Payoff require to fix
       objectives iteratively whereas AUGMECON2 requires to move all but one objective to
       the constraints and to vary the
       right-hand side (RHS) of these constraints. Setting this option >0.0 will relax
       these objective bounds/constraints which can be helpful for numerically
       challenging models. For method AUGMECON2 the relaxation of constraints is
       implemented relative to the distance between two grid points. Default: ``0.0``.
   * -
     - ``debug``
     - Set to ``1`` to activate debugging. This will create additional information being
       written to the log (see ``output``) as well as creating files to support debugging,
       e.g. if ``savepoint`` is activated a file ``savepoint_iteration_map.csv`` is written
       to the ``savepoint_dir`` that contains the mapping of savepoint files to the
       corresponding iteration. Set to ``2`` to additionally solve with
       :meth:`FreezeOptions(debug=True) <gamspy.FreezeOptions>`. Default: ``0``.
   * -
     - ``equality_rel_tol``
     - Relative tolerance to determine the equality of Pareto points. Two objective values
       :math:`obj_1` and :math:`obj_2` are considered equal if
       :math:`abs(obj_1-obj_2) \leq max(equality\_rel\_tol \times max(abs(obj_{min}),abs(obj_{max})), 1e-6)`.
       This formula is used to filter Pareto efficient points (see ``filter_efficient``), to
       determine if a new efficient point was found during the Sandwiching method, and to
       detect objectives that are constant in the payoff table (min == max). Default: ``0.0``.
   * -
     - ``fallback_solver``
     - Allows to specify fallback solver(s) for methods AUGMECON2, Lexicographic, Payoff,
       RandomWeighting and Sandwiching. For example: ``fallback_solver="xpress,gurobi"`` or
       ``fallback_solver=["xpress", "gurobi"]``. If at any iteration, a solve terminates
       with an unexpected solver status or model status, the solve is repeated using the
       fallback solver(s). If a fallback solver is able to solve the model
       successfully, the method continues normally. This can be helpful for models that
       suffer from numerical difficulties. Fallback solvers run with their default options.
       To give them options, map each fallback solver to its options (used in all phases),
       e.g. ``fallback_solver={"xpress": {"feastol": 1e-8}, "gurobi": None}``. Per default
       no fallback solver is used.
   * -
     - ``filter_efficient``
     - Remove dominated and duplicate points from the result of methods AUGMECON2 and
       RandomWeighting. Default: ``True``.
   * -
     - ``initial_solver_options``
     - Solver options for the solves of the initial phase (see `Methods`_). Default:
       ``None``, which means ``solver_options`` of
       :meth:`MultiObjectiveModel.solve <gamspy.MultiObjectiveModel.solve>` is used.
   * -
     - ``savepoint``
     - If set to ``True``, a GDX file with the solution of each Pareto point is saved. It
       contains all symbols of the container at that point. Existing files with the same names
       are overwritten. Default: ``False``.
   * -
     - ``savepoint_dir``
     - Set the directory where save point files should be saved. Per default the current
       working directory is used.
   * -
     - ``savepoint_filename``
     - Set the (base) name of the save point files. The file name gets extended by the
       row number of the Pareto point in ``pareto_points`` to generate unique file names
       as follows: ``<savepoint_filename>_<row>.gdx``. Per default this option is set to the
       name of the method. If an empty string is provided the file name matches exactly
       with the row number: ``<row>.gdx``.
   * - AUGMECON2 (:meth:`Augmecon2Options <gamspy.Augmecon2Options>`)
     - ``gridpoints``
     - Specify the number of grid points per objective function used as a constraint
       (default: ``10``). As an example, consider a model with three objective functions,
       the Augmented Epsilon Constraint method will optimize one objective function using
       the other two as constraints. With 10 grid points (default) the maximum number of
       runs will therefore be 10x10. In general, increasing the number of grid points
       increases the density of the approximation.
   * - RandomWeighting (:meth:`RandomWeightingOptions <gamspy.RandomWeightingOptions>`)
     - ``iterations``
     - Terminating condition in terms of iterations of the main phase: a whole number
       greater than 0, or ``inf``. Default: ``inf``, so by default the method runs until
       ``time_limit`` is reached.
   * -
     - ``seed``
     - Set the seed for the pseudo random number generator that generates the weights. Set
       to ``None`` to set the seed to a random number. Default: ``3141``.
   * -
     - ``time_limit``
     - Terminating condition in terms of time in seconds for the main phase.
       Default: ``3600``.
   * - Sandwiching (:meth:`SandwichingOptions <gamspy.SandwichingOptions>`)
     - ``gap``
     - Terminating condition in terms of a gap (default: ``0.01``). The gap is calculated
       by the current maximum distance between the inner and outer approximation divided
       by the initial maximum distance.
   * -
     - ``time_limit``
     - Terminating condition in terms of time in seconds for the main phase.
       Default: ``3600``.

The examples below show how to plot the returned DataFrame with
`matplotlib <https://matplotlib.org/>`_.

Methods
=======

This section gives an introduction and details on the implemented methods for MOO. Most
of the implemented methods are so-called a-posteriori (or generation) methods, generating
the Pareto efficient set (or a representative subset of it) for the user to then analyse
and choose from. Lexicographic is the exception: it returns a single point, not a front.

Every method starts with an *initial phase* of lexicographic optimizations (see
`Introduction`_), for example to compute the payoff table (see `Payoff`_). The rest of a
method is its *main phase*.

Augmented Epsilon Constraint [AUGMECON2]
----------------------------------------

The Augmented Epsilon Constraint method (``method="augmecon2"``) optimizes one of the
objective functions using the other objective functions as constraints. By parametrical
variation in the right-hand side (RHS) of the constrained objective functions the
efficient solutions of the problem are
obtained. The implemented Augmented Epsilon Constraint method is based on:

Mavrotas, G., Effective implementation of the eps-constraint method in Multi-Objective
Mathematical Programming problems. Applied Mathematics and Computation 213, 2 (2009),
455-465. `doi:10.1016/j.amc.2009.03.037 <https://doi.org/10.1016/j.amc.2009.03.037>`__

Mavrotas, G., and Florios, K., An improved version of the augmented eps-constraint method
(AUGMECON2) for finding the exact Pareto set in Multi-Objective Integer Programming
problems. Applied Mathematics and Computation 219, 18 (2013), 9652-9669.
`doi:10.1016/j.amc.2013.03.002 <https://doi.org/10.1016/j.amc.2013.03.002>`__

The Augmented Epsilon Constraint method is a variation of the Epsilon Constraint method
that produces only efficient solutions (no weakly efficient solutions) and also avoids
redundant iterations as it can perform early exit from the relevant loops (that lead to
infeasible solutions) and exploits information from slack variables in every iteration.

Compared to the Random Weighting method the runs are exploited more efficiently and almost
every run produces a different efficient solution, thus obtaining a better representation
of the efficient set. Allowed model types: LP, MIP as well as corresponding Non Linear
cases. The method is able to find the exact Pareto set for integer programming problems by
appropriately tuning the number of grid points. The Augmented Epsilon Constraint method is
able to produce supported and non-supported efficient solutions.

Implementation details:

- The Augmented Epsilon Constraint method optimizes one of the objective functions using
  the other objective functions as constraints, incorporating the constraint part of the
  model as follows:

  | :math:`max (f_1(x) + eps \times (s_2/r_2+ 10^{-1} \times s_3/r_3+...+10^{-(p-2)} \times s_p/r_p))`
  | s.t.
  | :math:`f_2(x) - s_2 = e_2`
  | :math:`f_3(x) - s_3 = e_3`
  | ...
  | :math:`f_p(x) - s_p = e_p`
  | :math:`x \in S` and :math:`s_k \in \mathbb{R}^+`

  where :math:`x` is the vector of decision variables, :math:`S` is the feasible region,
  and :math:`f_1(x),f_2(x),...,f_p(x)` are the :math:`p` objective functions. :math:`e_k`
  are the parameters for the RHS for the specific iteration drawn from the grid points of
  the objective functions :math:`k` (:math:`k=2,3,...,p`). :math:`s_k` are slack or
  surplus variables, :math:`r_k` is the range of the :math:`k`-th objective function
  (calculated from the payoff table), and :math:`eps = 10^{-3}`.

- The method is implemented as follows: As a first step, the payoff table is computed
  (see `Payoff`_). From it we obtain the range of the :math:`p-1` objective functions that
  are used as constraints. The range of the
  :math:`k`-th objective function is divided into :math:`q_k` equal intervals using
  :math:`(q_k-1)` intermediate equidistant grid points, where :math:`q_k+1` is the
  ``gridpoints`` option. Thus, we have in total :math:`(q_k+1)` grid points that are used
  to vary parametrically the RHS (:math:`e_k`) of the :math:`k`-th objective. The total number of runs becomes
  :math:`(q_2+1)\times (q_3+1)\times ...\times (q_p+1)`.

  The discretization step for objective function :math:`k`:

  :math:`step_k=r_k/q_k`

  The RHS of the corresponding constraint in the :math:`i`-th iteration in the specific
  objective function will be:

  :math:`e_{ki} = fmin_k + i_k\times step_k`

  where :math:`fmin_k` is the minimum obtained from the payoff table and :math:`i_k` the
  counter for the specific objective function.

- At each iteration we check the surplus variable that corresponds to the innermost
  objective function (here :math:`k=2`) and calculate the bypass coefficient as:

  :math:`b = floor(s_2/step_2)`

  Where :math:`floor()` is a function that always rounds down and returns the largest
  integer less than or equal to a given number. When the surplus variable :math:`s_2` is
  larger than the :math:`step_2` it is implied that in the next iteration the same
  solution will be obtained with the surplus variable being :math:`s_2-step_2`.
  Therefore, the bypass coefficient actually indicates how many consecutive iterations can
  be bypassed.

- Early exit from the loop when the problem becomes infeasible for some combination of
  :math:`e_k`. The bounding strategy for each one of the objective functions starts from
  the more relaxed formulation (lower bound for maximization objective function or upper
  bound for a minimization) and move to the most strict. If we arrive to an infeasible
  solution there is no need to perform the remaining runs of the loop, as the problem will
  become even stricter.

Lexicographic
-------------

``method="lexicographic"`` runs a single lexicographic optimization (see
`Introduction`_) in the order the objectives were given to ``objectives=``, and returns
that one point - not a Pareto front. Useful when the objectives already have a strict
priority order and only one answer is needed.

Payoff
------

This method (``method="payoff"``) uses lexicographic optimization to calculate a payoff
table (see `Introduction`_ for details on lexicographic optimization). The
:math:`p \times p` payoff table contains the results of :math:`p` lexicographic
optimizations with orders
:math:`\lbrace f_1(x),f_2(x),...,f_p(x) \rbrace , \lbrace f_2(x),f_3(x),...,f_p(x),f_1(x) \rbrace , ..., \lbrace f_p(x),f_1(x),...,f_{p-1}(x) \rbrace`.
Row :math:`k` of the payoff table is the *anchor point* of objective :math:`f_k`: the
point where :math:`f_k` is at its optimum (within ``bounds_rel_tol``). The anchor points
are returned as ``pareto_points``. ``min`` and ``max`` hold each objective's minimum and
maximum over the anchor points and its single-objective optimum; the other methods use
them as the objectives' ranges.

Other MOO methods compute the payoff table as a first step.

Random Weighting [RandomWeighting]
----------------------------------

With the Random Weighting method (``method="randomweighting"``), the weighted sum of the
objective functions is optimized. By randomly varying the weights different Pareto points
are obtained.

Allowed model types: All model types with an objective variable, in particular LP, MIP,
NLP, and MINLP. Note that the Random Weighting method may spend a lot of runs that are
redundant in the sense that there can be a lot of combinations of weights that result in
the same efficient point. Also note that the Random Weighting method cannot produce
non-supported efficient solutions.

Implementation details:

- For Random Weighting the scaling of the objective functions has a strong influence on
  the obtained results. Therefore, as a first step, the payoff table is computed (see
  `Payoff`_), and the objective functions are scaled between 0 and 1 using the objective
  function ranges obtained from it.

Sandwiching [Sandwiching]
-------------------------

Sandwiching algorithms (``method="sandwiching"``) are used to approximate the Pareto front
by sandwiching the nondominated set between an inner and outer approximation. Sandwiching
algorithms iteratively improve both the inner approximation of the Pareto set (IPS) and the
outer approximation of the Pareto set (OPS) to minimize the distance between the
approximations. The implemented Sandwiching method is based on:

Koenen, M., Balvert, M., and Fleuren, HA. (2023). A Renewed Take on Weighted Sum in
Sandwich Algorithms: Modification of the Criterion Space. (Center Discussion Paper; Vol.
2023-012). CentER, Center for Economic Research.
`Tilburg University research portal
<https://research.tilburguniversity.edu/en/publications/a-renewed-take-on-weighted-sum-in-sandwich-algorithms-modificatio/>`__

An advantage of the Sandwiching method is that the distance between the IPS and OPS
provides an upper bound on the approximation error which can also be used as a termination
criterion for the algorithm. Please be aware that for more than two objectives the distance
using the definition of Koenen et al. (2023) can sometimes increase over the iterations.
Allowed model types: LP and RMIP. Sandwiching requires `scipy <https://scipy.org/>`_; if it
isn't installed in your environment, install it with ``pip install scipy``.

Implementation details:

- The Sandwiching algorithm of Koenen et al. (2023) is based on a weighted sum approach,
  i.e. the weighted sum of the objective functions is optimized. By varying the weights at
  each iteration the efficient points are obtained. The algorithm selects weights derived
  from the IPS that have the potential to reduce the approximation error the most.
- The IPS is a convex hull encompassed in the objective space formed by a set of efficient
  points and the OPS is formed by supporting halfspaces of those efficient points.
- The basic procedure of the algorithm can be described as follows:

  1. Compute the payoff table (see `Payoff`_) and initialize the IPS and OPS using the
     anchor points and the *pseudo nadir point*, which combines each objective's worst
     value in the payoff table. These points also define the initial bounding box of the
     objective space.
  2. Expand the IPS based on its distance to the OPS. For each relevant hyperplane of the convex
     hull of the IPS, determine the distance to the OPS and find the hyperplane for
     which the current distance from the IPS to the OPS is maximal. The normal of this
     hyperplane will be used as weights in the current iteration. If a new efficient point
     is found, update the IPS and OPS, otherwise set the distance of the current hyperplane
     to zero. The procedure is repeated until a stopping criterion is met (see options
     ``gap`` or ``time_limit``).

- The distance between IPS and OPS is calculated with only the relevant subset of the
  OPS inequalities ("SUB" in Koenen et al. (2023)), not all of them.
- The scaling of the objective functions has a strong influence on the obtained results.
  Therefore, the objective functions are scaled between 0 and 1 using the objective
  function ranges obtained from the payoff table.
- Besides the Pareto points, the result contains the *facets* of the final IPS: the flat
  pieces of its boundary that approximate the Pareto front. Each facet is given by the
  Pareto points at its corners, as row indices into ``pareto_points``: an edge between two
  points for two objectives, a triangle for three, and so on. Use them to draw the
  approximated front (see `Example 3: Solve the bensolvehedron benchmark model with
  Sandwiching`_).

Examples
========

Example 1: Solve a scalable multi-objective knapsack model with AUGMECON2
--------------------------------------------------------------------------

The following example demonstrates how to solve a multi-objective knapsack model (MIP)
using GAMSPy:

.. code-block:: python

    import gamspy as gp

    nb_itm, nb_dim, nb_obj = 50, 2, 2

    m = gp.Container()
    i = gp.Set(m, "i", records=[f"i{n}" for n in range(1, nb_itm + 1)], description="items")
    j = gp.Set(m, "j", records=[f"j{n}" for n in range(1, nb_dim + 1)], description="weight dimensions")
    k = gp.Set(m, "k", records=[f"k{n}" for n in range(1, nb_obj + 1)], description="value dimensions")

    a = gp.Parameter(m, "a", domain=[i, j], description="weights of item i")
    c = gp.Parameter(m, "c", domain=[i, k], description="values of item i")
    b = gp.Parameter(m, "b", domain=j, description="knapsack capacity for weight j")
    a[i, j] = gp.math.uniformInt(1, 100)
    c[i, k] = gp.math.uniformInt(1, 100)
    b[j] = gp.math.uniformInt(1, 100) * nb_itm / 4

    X = gp.Variable(m, "X", type="Binary", domain=i, description="decision variables")

    con = gp.Equation(m, "con", domain=j, description="capacity constraints")
    con[j] = gp.Sum(i, a[i, j] * X[i]) <= b[j]

    objectives = [
        gp.Objective(gp.Sum(i, c[i, kk] * X[i]), "max", name=kk)
        for kk in k.toList()
    ]

    moo = gp.MultiObjectiveModel(
        m, objectives=objectives, equations=[con], problem="MIP"
    )

    pareto_front = moo.solve(
        method="augmecon2",
        method_options=gp.Augmecon2Options(gridpoints=20),
        solver="cplex",
        solver_options={"threads": 1},
    )
    print(pareto_front.pareto_points)

The example is easily scalable by allowing to set the number of items, the number of
weight dimensions and the number of objectives through ``nb_itm``, ``nb_dim`` and
``nb_obj``. The model is solved using the AUGMECON2 method with 20 gridpoints. The
objective function values of the Pareto points found are returned in
``pareto_front.pareto_points``:

.. code-block:: text

            k1      k2
    0   1137.0   783.0
    1   1130.0   827.0
    2   1121.0   876.0
    3   1105.0   932.0
    4   1091.0   946.0
    5   1088.0   955.0
    6   1063.0   990.0
    7   1049.0  1004.0
    8   1030.0  1024.0
    9   1005.0  1037.0
    10   972.0  1052.0
    11   956.0  1062.0
    12   953.0  1076.0

With matplotlib installed, a plot of the Pareto points can be generated:

.. code-block:: python

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    points = pareto_front.pareto_points
    ax.scatter(points["k1"], points["k2"])
    ax.set_xlabel("k1 (max)")
    ax.set_ylabel("k2 (max)")
    ax.set_title("Pareto points")
    ax.grid(True)
    plt.show()

.. image:: ../images/moo_knapsack.png
  :alt: Pareto points for the knapsack problem with two objectives
  :align: center

Example 2: Solve a two-objective power generation model with Payoff and AUGMECON2
-------------------------------------------------------------------------------------

The following example demonstrates how to solve a multi-objective power generation model
(LP) using GAMSPy:

.. code-block:: python

    import gamspy as gp

    m = gp.Container()

    p = gp.Set(m, "p", records=["Lignite", "Oil", "Gas", "RES"], description="power generation units")
    i = gp.Set(m, "i", records=["base", "middle", "peak"], description="load areas")
    pi = gp.Set(
        m,
        "pi",
        domain=[p, i],
        records=[
            ("Lignite", "base"), ("Lignite", "middle"),
            ("Oil", "middle"), ("Oil", "peak"),
            ("Gas", "base"), ("Gas", "middle"), ("Gas", "peak"),
            ("RES", "base"), ("RES", "peak"),
        ],
        description="availability of unit for load types",
    )

    pdata = gp.Parameter(
        m,
        "pdata",
        domain=["*", p],
        records=[
            ["capacity", "Lignite", 61000], ["capacity", "Oil", 25000],
            ["capacity", "Gas", 42000], ["capacity", "RES", 20000],
            ["cost", "Lignite", 30], ["cost", "Oil", 75],
            ["cost", "Gas", 60], ["cost", "RES", 90],
            ["CO2emission", "Lignite", 1.44], ["CO2emission", "Oil", 0.72],
            ["CO2emission", "Gas", 0.45],
        ],
    )
    df = gp.Parameter(
        m, "df", domain=i, records=[("base", 0.6), ("middle", 0.3), ("peak", 0.1)],
        description="demand fraction for load type",
    )
    demand = gp.Parameter(m, "demand", domain=i, description="demand for load type in GWh")
    demand[i] = 64000 * df[i]

    x = gp.Variable(m, "x", type="Positive", domain=[p, i], description="production level of unit in load area in GWh")
    z_cost = gp.Variable(m, "z_cost", description="cost in K$")
    z_co2 = gp.Variable(m, "z_co2", description="CO2 emissions in Kt")

    objcost = gp.Equation(m, "objcost", definition=gp.Sum(pi[p, i], pdata["cost", p] * x[p, i]) == z_cost)
    objco2 = gp.Equation(m, "objco2", definition=gp.Sum(pi[p, i], pdata["CO2emission", p] * x[p, i]) == z_co2)
    defcap = gp.Equation(m, "defcap", domain=p, description="capacity constraint")
    defcap[p] = gp.Sum(pi[p, i], x[p, i]) <= pdata["capacity", p]
    defdem = gp.Equation(m, "defdem", domain=i, description="demand satisfaction")
    defdem[i] = gp.Sum(pi[p, i], x[p, i]) >= demand[i]

    moo = gp.MultiObjectiveModel(
        m,
        name="example",
        objectives=[
            gp.Objective(z_cost, "min", name="cost"),
            gp.Objective(z_co2, "min", name="CO2emission"),
        ],
        equations=[objcost, objco2, defcap, defdem],
        problem="LP",
    )

The payoff table shows the range of each objective: ``pareto_points`` holds the anchor
points, and ``min``/``max`` each objective's range across them:

.. code-block:: python

    payoff = moo.solve(method="payoff")
    print(payoff.pareto_points)
    print(payoff.min)
    print(payoff.max)

.. code-block:: text

                      cost  CO2emission
    cost         2112000.0      85824.0
    CO2emission  4470000.0      20340.0
    cost           2112000.0
    CO2emission      20340.0
    Name: min, dtype: float64
    cost           4470000.0
    CO2emission      85824.0
    Name: max, dtype: float64

The model is solved using the AUGMECON2 method with 10 gridpoints. The objective function
values of the Pareto points found are returned in ``pareto_front.pareto_points``:

.. code-block:: python

    pareto_front = moo.solve(
        method="augmecon2",
        method_options=gp.Augmecon2Options(gridpoints=10),
        moo_options=gp.MultiObjectiveOptions(
            savepoint=True, savepoint_dir="savepoints", savepoint_filename="point"
        ),
    )
    print(pareto_front.pareto_points)

.. code-block:: text

               cost  CO2emission
    0  2.112000e+06      85824.0
    1  2.332485e+06      78548.0
    2  2.552970e+06      71272.0
    3  2.773455e+06      63996.0
    4  2.993939e+06      56720.0
    5  3.227333e+06      49444.0
    6  3.530500e+06      42168.0
    7  3.833667e+06      34892.0
    8  4.136833e+06      27616.0
    9  4.470000e+06      20340.0

In addition, ``savepoint`` is activated and thus, for each Pareto point a GDX file that
contains information on the solution point will be written. The file of the Pareto point
in row ``r`` is ``savepoints/point_<r>.gdx``, and ``pareto_front.savepoints[r]`` holds its
path. It can be loaded into a new container, for example to inspect the production
levels ``x``:

.. code-block:: python

    solution = gp.Container(load_from=pareto_front.savepoints[0])
    print(solution["x"].records[["p", "i", "level"]])

.. code-block:: text

             p       i    level
    0  Lignite    base  38400.0
    1  Lignite  middle  19200.0
    2      Oil  middle      0.0
    3      Oil    peak      0.0
    4      Gas  middle      0.0
    5      Gas    peak   6400.0
    6      RES    base      0.0
    7      RES    peak      0.0

With matplotlib installed, a plot of the Pareto points can be generated. Here
``CO2emission`` is used as a constraint, so ``pareto_front.grid`` holds its grid points,
drawn as dashed lines:

.. code-block:: python

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    points = pareto_front.pareto_points
    for rhs in pareto_front.grid["CO2emission"]:
        ax.axhline(rhs, color="lightgray", linestyle="--", linewidth=0.8)
    ax.scatter(points["cost"], points["CO2emission"])
    ax.set_xlabel("cost (min)")
    ax.set_ylabel("CO2emission (min)")
    ax.set_title("Pareto points")
    plt.show()

.. image:: ../images/moo_power.png
  :alt: Pareto points for the power generation problem with two objectives
  :align: center

Example 3: Solve the bensolvehedron benchmark model with Sandwiching
----------------------------------------------------------------------

The ``bensolvehedron`` model is a scalable benchmark instance from the
`Bensolve <http://www.bensolve.org/>`_ project for multi-objective linear programs. With
three objectives it produces a genuinely three-dimensional, curved Pareto front, which
makes it a good showcase for the Sandwiching method:

.. code-block:: python

    import itertools

    import pandas as pd
    import gamspy as gp

    p_val, m_val = 3, 3
    p2m = p_val + 2 * m_val
    n_val = p2m**p_val
    n2_val = 2 * n_val

    m = gp.Container()
    p = gp.Set(m, "p", records=[f"p{i + 1}" for i in range(p_val)], description="objectives")
    n2 = gp.Set(m, "n2", records=[f"n{i + 1}" for i in range(n2_val)], description="variables 2x")
    n = gp.Set(m, "n", domain=[n2], records=[f"n{i + 1}" for i in range(n_val)], description="variables")

    A = gp.Parameter(m, "A", domain=[n2, n], description="constraint matrix")
    b = gp.Parameter(m, "b", domain=[n2], description="constraint vector")
    C = gp.Parameter(m, "C", domain=[p, n], description="objective matrix")

    A[n, n] = 1
    A[n2, n].where[gp.Ord(n2) == gp.Ord(n) + n_val] = -1
    b[n] = 1

    c_vals = [i - (p2m - 1) / 2 - 1 for i in range(1, p2m + 1)]
    combinations = list(itertools.product(c_vals, repeat=p_val))
    C_records = [
        (f"p{p_idx + 1}", f"n{n_idx + 1}", combinations[n_idx][p_idx])
        for n_idx in range(n_val)
        for p_idx in range(p_val)
    ]
    C.setRecords(pd.DataFrame(C_records, columns=["p", "n", "value"]))

    X = gp.Variable(m, "X", domain=[n], type="Positive", description="decision variables")
    Z = [gp.Variable(m, f"Z_{i + 1}", description=f"objective {i + 1}") for i in range(p_val)]

    constraints = gp.Equation(m, "constraints", domain=[n2])
    constraints[n2] = gp.Sum(n, A[n2, n] * X[n]) <= b[n2]

    objective_eqs = []
    for i in range(p_val):
        eq = gp.Equation(m, f"obj_eq_{i + 1}")
        eq[...] = Z[i] == gp.Sum(n, C[f"p{i + 1}", n] * X[n])
        objective_eqs.append(eq)

    objectives = [gp.Objective(Z[i], "min", name=f"p{i + 1}") for i in range(p_val)]

    moo = gp.MultiObjectiveModel(
        m,
        name="bensolvehedron",
        objectives=objectives,
        equations=objective_eqs + [constraints],
        problem="LP",
    )

    pareto_front = moo.solve(method="sandwiching")
    print(pareto_front.pareto_points)

.. code-block:: text

            p1     p2     p3
    0   -810.0  -90.0  -10.0
    1   -810.0  -10.0  -90.0
    2   -792.0 -154.0  -54.0
    3   -790.0 -130.0 -110.0
    4   -790.0  -68.0 -156.0
    ..     ...    ...    ...
    160  -10.0 -630.0 -450.0
    161  -10.0 -450.0 -630.0
    162  -10.0 -324.0 -720.0
    163  -10.0 -216.0 -774.0
    164  -10.0  -90.0 -810.0

    [165 rows x 3 columns]

Sandwiching's result is more than a cloud of points: it is the vertex set of a polyhedron,
so it is best viewed rotating with its edges drawn in too. For that, ``pareto_front.facets``
lists the polyhedron's triangular facets, each one a tuple of three row indices into
``pareto_front.pareto_points``:

.. code-block:: python

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.ticker import MaxNLocator

    points = pareto_front.pareto_points[["p1", "p2", "p3"]].to_numpy()
    facets = pareto_front.facets

    fig = plt.figure(figsize=(6.8, 5.6), dpi=80)
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*points.T, color="#1f77b4", s=20)
    for facet in facets:
        for i, j in [(0, 1), (0, 2), (1, 2)]:
            ax.plot(*points[[facet[i], facet[j]]].T, color="#1f77b4", linewidth=1)
    ax.set_xlabel("p1 (min)", labelpad=9, fontsize=13)
    ax.set_ylabel("p2 (min)", labelpad=9, fontsize=13)
    ax.set_zlabel("p3 (min)", labelpad=9, fontsize=13)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(labelsize=11)
    fig.tight_layout(pad=1.2)

    anim = FuncAnimation(
        fig,
        lambda angle: ax.view_init(elev=20, azim=angle),
        frames=range(-60, 300, 10),
        interval=450,
    )
    anim.save("pareto_front.gif", writer="pillow")

.. image:: ../images/moo_sandwiching_bensolvehedron.gif
  :alt: Rotating 3D Pareto front of the bensolvehedron benchmark model
  :align: center
