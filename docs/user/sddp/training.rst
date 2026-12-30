.. _sddp_training:

.. meta::
   :description: Training an SDDP policy in GAMSPy: iterations, early stopping, the optimality gap
   :keywords: SDDP, train, convergence, early stopping, rel_tol, patience, gap_paths, optimality gap, GAMSPy, gamspy

************************
Training and Convergence
************************

``train()`` runs the SDDP forward/backward iterations (explained in
:doc:`how_it_works`) and returns an ``SDDPResult`` holding the
lower bound and the convergence history.

.. code-block:: python

   result = sddp.train(n_iter=20, rel_tol=1e-3, patience=3)

Iterations and early stopping
=============================

``n_iter`` sets the maximum number of training iterations. If training reaches
this limit, it stops and sets ``result.stop_reason`` to ``"max_iter"``.

Set ``rel_tol`` to enable early stopping based on progress in the lower bound.
In the case where relative improvement stays below ``rel_tol`` for ``patience``
consecutive iterations, training stops and sets ``result.stop_reason`` to ``"converged"``.
An improvement at or above this threshold resets the count. With
``rel_tol=None`` (the default), the early stopping check is disabled.

To train a risk-averse policy, pass ``risk=``; see :doc:`risk`.

.. _sddp_solve_failures:

Unsuccessful solves
===================

SDDP checks every required scenario before using its results. Each LP must
report ``ModelStatus.OptimalGlobal`` and ``SolveStatus.NormalCompletion``.
These checks also apply when measuring or remeasuring the lower bound.

Suppose a hydropower reservoir must release 4 units of water next month to
generate electricity. In one training iteration, the reservoir starts that
month with 1 unit in storage. With no inflow and at most 1 unit of imported
water, it can release at most 2 units, so the release requirement is
infeasible. SDDP can then learn a rule requiring the previous month to leave
at least 3 units in storage, enough to release 4 with 1 unit of imported
water. This rule is called a **feasibility cut**.

Training handles this automatically. When SDDP adds a feasibility cut during
the forward pass, it retries the same sampled paths. Several retries may be
necessary to revise decisions at earlier stages. SDDP allows up to 20 retries
per iteration and reports each retry when ``verbose=True``.

If the first stage has no feasible decision at the given initial state, or
training cannot recover from a later failure, ``train()`` stops with an error.
Other solver errors still stop training.
When a ``ValidationError`` names a stage and scenario, start by checking the
model inputs and constraints for that case.

How do optimality cuts and feasibility cuts differ?
---------------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Question
     - Optimality cuts
     - Feasibility cuts
   * - What do they do?
     - Give a lower bound on future costs, such as the cost of importing
       water.
     - Rule out decisions that make a later stage infeasible. In the
       example above, the reservoir must enter the dry month with at least
       3 units of water.
   * - When are they created?
     - During the backward pass, once all scenarios for a trial have
       solved to optimality.
     - During either pass, when a subproblem is infeasible and SDDP can
       learn a restriction that excludes the failing state.
   * - Can older cuts be set aside during training?
     - Yes. The next section shows how.
     - These cuts stay active throughout training.

.. _sddp_cut_pool:

Bounding the cut pool
=====================

Optimality cuts accumulate during training (see the note in
:doc:`how_it_works`). The subproblems therefore grow as training runs, and each
iteration solves slightly more slowly than the last. On a short run this is
invisible; on a long run over many stages it adds up.

``cut_selection`` bounds the pool of active optimality cuts. A
:meth:`LastCuts <gamspy.formulations.sddp.LastCuts>` strategy keeps the
optimality cuts from the most recent ``keep_iter`` iterations and deactivates
the older ones.

.. code-block:: python

   from gamspy.formulations.sddp import LastCuts

   result = sddp.train(n_iter=500, cut_selection=LastCuts(keep_iter=50))

``keep_iter`` counts *iterations*. One iteration contributes up to
``n_trials`` optimality cuts to every stage transition. With
``n_trials=5`` and ``keep_iter=50``, the window holds at most 250 optimality
cuts on each cost-to-go.

The default, ``cut_selection=None``, keeps every cut and is identical to not
passing the argument at all.

.. note::
   Dropping cuts means the lower bound is no longer guaranteed to rise every
   iteration: retiring a cut that was holding the bound up can lower it. Training
   handles this for you. Before it reports convergence it re-checks the bound
   against the *full* set of cuts generated so far, and when training finishes
   it restores the full set, so the returned ``lower_bound`` and the trained
   policy reflect every cut. Cut selection only ever speeds up training; it
   does not change the policy you get.

``result.cut_selection`` echoes the strategy used, and
``result.selection_bound_gap_pct`` reports how much bound the window was
giving up at the end. Near zero means the window cost almost nothing, so cut
selection was effectively free; a large value means ``keep_iter`` was too
small, and a bigger pool would likely reach the same bound in fewer
iterations.

Setting ``keep_iter`` to at least ``n_iter`` can never retire a cut, so
training warns and drops to plain no selection; ``result.cut_selection`` is
then ``None`` and ``result.selection_bound_gap_pct`` is ``nan``.

The result
==========

``SDDPResult`` carries the outcome of the run:

- ``lower_bound``: the rigorous lower bound at the final iteration.
- ``iterations_run``: how many iterations actually ran.
- ``stop_reason``: ``"converged"``, ``"max_iter"`` or ``"interrupted"``.
- ``convergence_table``: the per-iteration bounds.

``print(result)`` prints the summary box shown in the
:doc:`tutorial <clearlake>`. When the instance is verbose (the default),
training also prints one row per iteration as it goes.

Measuring the optimality gap
============================

The lower bound tells you how good the policy *could* be, not how good it *is*.
Passing ``gap_paths`` runs an out-of-sample Monte Carlo of the trained policy
after training and reports an estimated gap:

.. code-block:: python

   result = sddp.train(n_iter=20, rel_tol=1e-3, patience=3, gap_paths=500)

.. code-block:: text

     Policy cost             :    6.900000E+1 ±  2.446388E+1   (500 MC paths, 95% CI)
     Estimated optimality gap:        0.0000 %

The gap estimate assumes the policy is feasible on every path the model
allows. A successful simulation checks feasibility only on the paths it
samples. If the simulation encounters an infeasible path, it raises an error.
Set ``gap_paths=0`` (the default) to skip this evaluation.

.. note::
   This gap is only meaningful for risk-neutral training. With
   ``risk=CVaR(...)`` the lower bound is the risk-adjusted cost while the
   simulation still reports the plain average cost, so the two do not line up
   and ``optimality_gap_pct`` is not an optimality gap; ignore it in that case.
   ``policy_cost_mean`` on its own still tells you the policy's average cost
   over the sampled paths, though not the tail cost that ``risk=CVaR(...)``
   trains against.

Interrupting training
=====================

Press :kbd:`Ctrl+C` once to request a stop after the current iteration.
``train()`` returns a result where ``stop_reason`` is ``"interrupted"``,
and cuts from completed iterations remain usable. Press :kbd:`Ctrl+C`
again to abort with ``KeyboardInterrupt``.


If the reported solve failures are all user interruptions
(``SolveStatus.UserInterrupt``), training returns the results from completed iterations and discards any unfinished ones.
If training cannot recover from a solve failure, it raises an error even if
the user requested a stop.

.. seealso::
   The :doc:`ClearLake tutorial <clearlake>` shows a full training run and its
   summary; :doc:`how_it_works` explains what each iteration
   does and why the lower bound can be trusted.
