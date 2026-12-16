GAMSPy 1.31.1 (2026-12-16)
==========================

New features
------------
- #1025: A solve that finds a solution now issues an EmptyEquationWarning when an equation in the model generated no rows, which usually means that its data is missing.

Improvements in existing functionality
--------------------------------------
- #1013: Add ModelStatus.Optimal as an alias of ModelStatus.OptimalGlobal.
- #1015: Improve error message of symbol name clashes that differ only in case.
- #1016: The error for a reserved name now names the rejected word instead of listing every reserved word.
- #1019: Error messages for duplicate records and domain violations now list the offending records, and GAMS error summaries no longer include the listing trailer.
- #1020: Deprecated solver options throw a warning instead of a ValidationError.
- #1021: Objective variables that are not free, such as integer or positive variables, are now wrapped in a free objective variable instead of raising a ValidationError, so their bounds and integrality are kept.

Bug fixes
---------
- #957: Fix ``SDDP.policy()`` clearing variable bounds in the trained model by solving
  each query on an independent copy of the model.
- #987: Preserve exact-zero noise realizations in SDDP scenario updates during training and
  simulation.

Improved documentation
----------------------
- #1014: Show Domain(...).where[...] for conditions on several indices in the Sum, Product, Smin and Smax examples, the GAMS translation guide and llms.txt.


