MultiObjectiveModel
===================

.. meta::
   :description: Reference page for GAMSPy MultiObjectiveModel (gamspy.MultiObjectiveModel)
   :keywords: Reference, MultiObjectiveModel, Objective, Multi-objective, Pareto, GAMSPy, gamspy, GAMS, gams

.. autoclass:: gamspy.MultiObjectiveModel
   :members:
   :show-inheritance:

.. autoclass:: gamspy.Objective
   :show-inheritance:

.. autoclass:: gamspy.MultiObjectiveResult
   :members: pareto_points, min, max, facets, grid, savepoints

.. autoclass:: gamspy.MultiObjectiveOptions
   :members: debug, savepoint, savepoint_dir, savepoint_filename, filter_efficient, equality_rel_tol, bounds_rel_tol, fallback_solver, initial_solver_options

.. autoclass:: gamspy.Augmecon2Options
   :members: gridpoints

.. autoclass:: gamspy.RandomWeightingOptions
   :members: iterations, time_limit, seed

.. autoclass:: gamspy.SandwichingOptions
   :members: gap, time_limit
