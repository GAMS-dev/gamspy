GAMSPy 1.31.0 (2026-12-08)
==========================

New features
------------
- #1007: Add ``--json`` to ``gamspy --version``, ``gamspy list solvers``, ``gamspy show license``, ``gamspy show base``, ``gamspy gdx dump`` and ``gamspy gdx diff`` to print machine-readable JSON.
- #700: Add multi-objective optimization with ``MultiObjectiveModel``, supporting the lexicographic payoff table, a standalone Lexicographic method, AUGMECON2 (augmented epsilon-constraint), Random Weighting and Sandwiching methods. See the new Multi-Objective Optimization user guide page.

Improvements in existing functionality
--------------------------------------
- #708: Validate the values given to gp.set_options and the GAMSPY_<option_name> environment variables with Pydantic.

Bug fixes
---------
- #1000: Fix equation definitions that compare Ord, or Card on the left side with a variable term on the right side.
- #1001: Fix serializing a container whose model matches an equation to a sequence of variables.
- #1002: Fix creating a symbol again under its existing name without records clearing its records on the Python side while GAMS kept them.
- #1003: Fix NumPy array records of a Parameter, Variable or Equation being assigned to the wrong elements when a domain set still had unused categories.
- #1008: Fix gp.deserialize failing for a model with sense="FEASIBILITY" that was not solved before serialization.
- #1009: gamspy gdx diff exits with 2 or higher for an error instead of 1, which also means that the files differ.

Improved documentation
----------------------
- #708: Publish llms.txt and llms-full.txt with the documentation so that LLMs and coding agents can find and read the GAMSPy docs better.

Dependencies
------------
- #1007: Raise the floor for typer version to 0.28.0.
- #1010: Upgrade the minimum version of gamspy_base and gamsapi to 55.1.0.

Miscellaneous internal changes
------------------------------
- #1007: Use pytest's temporary directories in the CLI tests so they can run in parallel.


