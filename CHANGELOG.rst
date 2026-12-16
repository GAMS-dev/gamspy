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

GAMSPy 1.30.2 (2026-11-30)
==========================

Improvements in existing functionality
--------------------------------------
- #986: Allow multidimensional singleton sets.
- #989: Build ``.where`` conditions on access so expression trees no longer form reference cycles and are freed without the garbage collector.
- #990: Optimize the discovery of the symbols to send to GAMS.
- #991: Reuse the parameter file of a GAMS job when its content has not changed.
- #994: Validate solver options without reading the solver's option definition file again on every solve.
- #995: Create variable/equation attributes lazily.
- #996: Build expressions about twice as fast by skipping domain validation when a symbol is indexed with its own declared domain, skipping special-value checks for ordinary float constants, and computing expression domain bookkeeping only when it is needed.
- #997: Read the levels and marginals of a variable or equation over its own domain from the symbol records instead of running a GAMS job.
- #998: Write MIRO output data once at exit instead of after every statement, which made each statement as slow as unloading all MIRO outputs.

Bug fixes
---------
- #982: Fix solution levels and marginals of zero being read as EPS after a frozen solve.
- #983: Creating a model with the name of an existing model now redefines and returns that model, as symbols do, instead of creating a second model that shares its objective.
- #991: Fix Parameter.setRecords with a number writing the special values EPS, NA and UNDEF and booleans incorrectly into GAMS code.
- #992: Fix Variable/Equation.setRecords with a dict of arrays dropping every record whose given attributes are all 0.
- #993: Fix numpy array ingestion of scalar parameters, variables and equations whose records are all defaults.
- #999: Fix on prem license server certificate path.

CI/CD changes
-------------
- #988: Attach a CycloneDX SBOM of the runtime dependencies to each GitHub release.

GAMSPy 1.30.1 (2026-11-20)
==========================

New features
------------
- #963: Added domain info to GAMS MIRO contract.
- #966: Add ``Model.feasibilityRelaxation`` to relax equations with slack variables and find the minimal violation (sum, sum of squares or count) of an infeasible model.
- #967: Symbol names now autocomplete in container["..."] in IPython and Jupyter.

Improvements in existing functionality
--------------------------------------
- #981: Enhance the PWL Interval formulation by reducing the number of constraints it
  generates by using nonnegative distances from segment starts.

Bug fixes
---------
- #966: Fix equation definitions with ``where`` on the equation itself, e.g. ``e.where[c > 0] = x >= 2``: they are now stored as the definition of the equation, and indexed equations get their domain in the generated GAMS code.
- #978: Fix the domain of operations over an indexed subset.

CI/CD changes
-------------
- #965: Switch the build backend from setuptools to uv_build.

Miscellaneous internal changes
------------------------------
- #985: Add projection_tolerance option.

GAMSPy 1.30.0 (2026-11-12)
==========================

New features
------------
- #604: Add ``separator`` and ``delimiters`` arguments to ``Equation.latexRepr`` and a ``separator`` argument to ``Model.toLatex``, use ``\quad`` instead of ``\hfill`` before the domain, and add ``Model.toMarkdown``.
- #855: Added non-blocking solves via the new ``Model.solveAsync`` method, which submits the 
  solve and immediately returns a ``SolveHandle``. Multiple instances of the same model 
  can be in flight in parallel.
- #876: Add ``DomainViolationError``, the ``drop_domain_violations`` argument and ``findDomainViolations()`` to handle records outside a symbol's domain.
- #942: Add ``Model.getModelInstance`` to inspect the generated model instance.
- #959: Add reify formulation to gamspy.formulations for creating a binary variable that indicates whether a constraint holds.
- #960: Add ``solver`` and ``solver_options`` arguments to ``SDDP`` and ``SDDP.load``
  to configure all SDDP model solves.

Improvements in existing functionality
--------------------------------------
- #961: Install and uninstall add-on solvers, and determine the installed solvers and the solvers a license covers through gamspy_base instead of the GAMSPy CLI.

Bug fixes
---------
- #956: Fix ``gamspy uninstall solver`` failing when the GAMSPy user directory does not exist.
- #962: Fix zero-state propagation between stages in SDDP training and simulation.

Deprecations
------------
- #855: Deprecated ``is_blocking=False`` on ``EngineClient`` and ``NeosClient``. Constructing a 
  client with it now emits a ``DeprecationWarning``; use ``Model.solveAsync(backend=..., client=...)`` 
  instead, which returns a ``SolveHandle`` that loads the solution back into the model.
- #876: Deprecate the ``DROP_DOMAIN_VIOLATIONS`` option in favor of the ``drop_domain_violations`` argument.

Dependencies
------------
- #961: Upgrade the minimum version of gamspy_base and gamsapi to 54.7.0.

CI/CD changes
-------------
- #952: Replace the unmaintained detect-secrets pre-commit hook with betterleaks and add a hook that flags code run at interpreter startup from site-packages.

GAMSPy 1.29.3 (2026-11-04)
==========================

New features
------------
- #863: Expose the commands of the GAMSPy CLI as Python functions in ``gamspy.cli``, e.g. ``gamspy.cli.install_solver("highs")``.
- #937: Support listing, cancelling and tagging GAMS Engine jobs, reading text and stream entries, and querying the version, usage, quotas and namespace models.
- #940: Implement ``logical_and``, ``logical_or``, ``logical_not``, ``logical_xor``, ``logical_imp`` and ``logical_eqv`` for modeling logical relations between binary variables.
- #950: Add an optional ``report`` argument to ``GUSSScenarioDict.add_options`` that collects per-scenario model attributes, such as ``ModelStat`` and ``SolveStat``, into a parameter after each GUSS solve.

Bug fixes
---------
- #950: Prevent SDDP from using unsuccessful solve results when building cuts, measuring bounds, simulating, or querying a policy.
- #954: Respect the solver set for the problem type (e.g. ``lp``) in container options or solve options when ``solver`` is not given.

CI/CD changes
-------------
- #951: Install licenses and solvers in tests into a temporary license file and a fresh virtual environment instead of the active environment.
- #953: Publish to PyPI from GitHub Actions via trusted publishing so releases carry provenance.

GAMSPy 1.29.2 (2026-10-27)
==========================

New features
------------
- #565: Add ``unicodeRepr`` to symbols, expressions, and operations to represent them in mathematical notation with Unicode characters, and ``Model.toUnicode`` to represent a whole model like ``Model.toLatex`` does.
- #923: Add an optional ``restrict`` argument to piecewise linear formulations and ``pwlinear`` to apply PWL relationships only to selected indexed entries.

Improvements in existing functionality
--------------------------------------
- #720: ``Problem``, ``Sense``, ``EquationType``, ``VariableType``, and ``FileFormat`` are now ``StrEnum`` subclasses, so their members compare equal to their string values.
- #945: Conv1d, Conv2d, MaxPool2d, MinPool2d and AvgPool2d window set creation improvements.

Bug fixes
---------
- #938: Discard the statements of context managers such as ``gp.Loop``, ``gp.For`` etc. 
  that raised an exception instead of executing them later.
- #939: Stop changing the attributes of user given options object in place as it might affect the subsequent solves.
- #941: Stop leaving temporary ``autotemp`` symbols in the container when evaluating the records of an expression, operation, condition or implicit symbol fails.
- #944: Fix compilation errors for symbol and model descriptions that contain double quotes.
- #946: Fix attribute assignments that are ignoring literal indices and transposition.
- #947: Fix ``gp.math.trace`` modifying the domain of its input symbol.
- #948: Fix keeping the pre-freeze values of certain variables and equations after a frozen solve.

GAMSPy 1.29.1 (2026-10-16)
==========================

Bug fixes
---------
- #935: Fix domain violations when a set and a parameter are given the same datetime or timedelta labels. Reported by @grecht.

GAMSPy 1.29.0 (2026-10-15)
==========================

New features
------------
- #912: Added ``minimum``, ``maximum`` and ``absolute`` formulations to ``gamspy.formulations`` for modeling minimum, maximum and absolute value constraints.

Bug fixes
---------
- #912: Fix ``indicator`` failing when ``USE_PY_VAR_NAME`` is ``"yes"`` and adding symbols named after its internal Python variables otherwise.
- #921: Fix incorrect equation type bug on repeated GDX writes.
- #922: Fix writing and loading GDX files whose path contains a space, and resolve relative GDX paths against the current working directory of Python.
- #926: Fix wrong values being sent to GAMS when the records of a parameter are a column sliced from the records of a variable or equation.
- #928: Fix incorrect and invalid LaTeX output of latexRepr and toLatex.
- #929: Fix xor precedence.
- #932: Fixed the expiration date of time-limited licenses in ``gamspy show license``, which was 30 days earlier than the date GAMS reports.

Improved documentation
----------------------
- #918: Fix swapped wet and dry season inflow data in the ClearLake SDDP example and update the worked examples that the documentation derives from it.

Dependencies
------------
- #927: Add Python 3.15 support and drop Python 3.10 support.

Miscellaneous internal changes
------------------------------
- #893: Add linopy to IJKLM benchmark.
- #930: Unify the declaration, redeclaration, serialization and records handling of ``Set``, ``Parameter``, ``Variable`` and ``Equation`` in their common base class.
- #931: Set threads to 1 by default in model library tests to avoid cpu oversubscription in pipelines.

GAMSPy 1.28.1 (2026-10-02)
==========================

New features
------------
- #911: Added ``indicator`` formulation to ``gamspy.formulations`` for modeling indicator constraints, either reformulated or passed to the solver natively.
- #913: ``gp.If``, ``gp.ElseIf`` and ``gp.Else`` can now be used on the outermost level, and ``gp.If`` and ``gp.ElseIf`` accept an optional ``container`` argument.

Improvements in existing functionality
--------------------------------------
- #898: ``gamspy list solvers`` now shows a reduced, more readable table of solvers and tools, with a status column (licensed/installed) and one column per supported problem type, instead of a plain solver-to-problem-type listing.

Bug fixes
---------
- #904: Indexing a symbol with a set that an enclosing operation binds to a literal element, e.g. ``Sum(i["label"], p[i])``, no longer raises a false domain violation.
- #910: Corrected the equation list for the `cperfect` model and several incorrect `import` statements in the inlined example models.
- #914: Model attributes are now set after solving a model inside ``gp.Loop``, ``gp.For`` or ``gp.While``.

Improved documentation
----------------------
- #901: Rewrite the section on logical operators for better readability.

Deprecations
------------
- #898: The ``examiner2`` solver is deprecated and will be removed in a future release. ``Model.solve(solver="examiner2")`` now emits a ``DeprecationWarning`` and ``gamspy install solver examiner2`` prints a deprecation warning; use ``examiner`` instead.
  ``gamspy list solvers --installables`` (``-i``) is deprecated and will be removed in a future release; it now prints a deprecation warning. Use ``gamspy list solvers --all`` instead.

Miscellaneous internal changes
------------------------------
- #909: Move the socket connection to the GAMS process behind an execution engine abstraction to prepare the way for adding alternative local execution engines in the future.

GAMSPy 1.28.0 (2026-09-15)
==========================

New features
------------
- #880: Add the package wide option ``STRICT_POWER_OPERATOR`` which makes ``**`` generate ``rPower`` for every exponent, matching the GAMS ``**`` operator exactly.
- #889: Add typed symbol accessors to ``Container``: ``getSet``, ``getAlias``, ``getUniverseAlias``, ``getParameter``, ``getVariable``, ``getEquation``, and ``getSymbol(name, type)`` which narrows its return type to the requested symbol type.

Improvements in existing functionality
--------------------------------------
- #878: Internal performance improvements for `generateRecords`.
- #879: Setting records, converting them to and from numpy, and looking up UELs are all faster now, especially for symbols with large domains.
- #890: Every GAMSPy exception now derives from the new ``GamspyBaseException``, so a single ``except`` clause can handle any GAMSPy failure. ``GamspyException`` keeps covering only GAMS execution errors.
- #897: Added ``gamspy install solver --licensed`` to install every add-on solver permitted by the active license, and ``gamspy uninstall solver --unlicensed`` to uninstall installed add-on solvers no longer permitted by it.
- #899: Add the package wide option ``LICENSE_PATH`` (also settable via the ``GAMSPY_LICENSE_PATH`` environment variable) to use a license file without installing it.

Bug fixes
---------
- #880: Map ``**`` with a fractional exponent (e.g. ``x ** 2.9998``) to ``rPower`` instead of ``power``, which used to round it to the nearest integer.
- #881: Make SDDP training, simulation, and cut-selection bound evaluation work with the bundled demo license.
- #883: Merge the solver configuration of the ``cuopt`` release archive into the ``gamsconfig.yaml`` of the GAMS system directory instead of overwriting it.
- #887: An explicitly passed empty ``Container`` is no longer ignored inside a ``Container`` context manager and ``Alias``/``UniverseAlias`` redeclarations no longer emit a duplicate declaration.
- #890: whereMaxAbs now reports the record with the largest magnitude instead of None when that record holds a negative value.
- #893: ``set_options`` now raises ``ValidationError`` for an unrecognized option name instead of silently accepting it.
- #900: ``Model.freeze`` now raises a ``ValidationError`` if a variable of the model ends with the reserved ``_var`` suffix instead of letting GAMS fix that variable to zero, and a failed ``freeze`` no longer leaves the model in a frozen state.

Improved documentation
----------------------
- #890: Add examples in the docstrings of ``find*``, ``count*``, ``where*``, and ``shape`` functions.
- #902: Fix swapped left and right gradients in the piecewise linear functions example.

CI/CD changes
-------------
- #882: Remove deprecated prek auto-update command. Use prek update instead.

Miscellaneous internal changes
------------------------------
- #886: Refactor test suite to decrease duplication.
- #892: Type check the ``formulations`` modules with ``ty`` instead of excluding them.

GAMSPy 1.27.0 (2026-08-21)
==========================

New features
------------
- #676: Allow filtering assignments by comparing a set or alias to an element label with ``==`` and ``!=``. For example, ``a[i].where[i == "i1"] = 0`` is now 
  equivalent to ``a[i].where[i.sameAs("i1")] = 0`` (and ``i != "i1"`` to ``~i.sameAs("i1")``). Expose the universe sentinel as ``gamspy.UNIVERSE``. Use 
  it wherever a domain is expected to leave that position undomain-checked, e.g. ``gp.Parameter(m, "misc", domain=[gp.UNIVERSE, r])``. It is now the 
  recommended way of specifying the GAMS universal set in symbol constructors.
- #760: Enhance piecewise linear formulations with heterogeneous indexed data,
  broadcasting across omitted domains, rays, and overlapping-chain support in
  Interval and DLog, and add a container-independent curve API through
  ``PWLCurve`` and ``pwlinear`` for selecting Interval, Convexity, or DLog.
- #877: Add NVIDIA cuOpt solver as an addon solver.

Improvements in existing functionality
--------------------------------------
- #598: Improve the performance of the frozen solves with a new hibernate mode. Generate records without materializing the dense cartesian product of the domains to avoid out of memory issues.

Bug fixes
---------
- #873: Quote the values of SCIP string options (e.g. ``solver_options={"lp/solver": "highs"}``) since SCIP's option file parser requires them to be enclosed in double quotes. 
  Char, and bool values as well as already quoted values are left untouched.

Deprecations
------------
- #676: Using the bare string ``"*"`` as a domain is soft-deprecated in favor of the new ``gamspy.UNIVERSE`` sentinel.
  ``"*"`` is still accepted everywhere and behaves identically (no warnings yet) but it may start emitting a
  ``DeprecationWarning`` in a future release, so prefer ``gamspy.UNIVERSE`` over ``"*"``.

GAMSPy 1.26.4 (2026-08-03)
==========================

Bug fixes
---------
- #30: Fix missing miro related attribute of set and parameter objects.

Acknowledgements
----------------
- #30 is reported by @jiedxu: https://github.com/GAMS-dev/gamspy/issues/30.


GAMSPy 1.26.3 (2026-08-03)
==========================

New features
------------
- #867: Add cut selection to the ``sddp`` module; keeps only the cuts from the most recent ``N`` iterations and deactivates the older ones, bounding the size of the subproblems.
- #871: Add `gamspy.sparse`` to mark the right-hand side of an assignment as a sparse assignment. 
  ``p[i] = gp.sparse(rhs)`` generates the GAMS sparse assignment ``p(i) $= rhs;`` which 
  only assigns where the right-hand side is non-zero. It is equivalent to ``p[i].where[rhs] = rhs`` 
  but evaluates the right-hand side only once, which can be significantly faster if the right-hand 
  side is expensive to evaluate.

Improvements in existing functionality
--------------------------------------
- #870: Move SDDP API from the top-level ``gamspy.formulations`` namespace to the dedicated ``gamspy.formulations.sddp`` namespace.

Bug fixes
---------
- #865: Fix missing parentheses in set.lag operations when the jump is a multi-term expression.
- #872: Fix a false negative domain validation when a lag/lead operation is nested in the index of another set.

GAMSPy 1.26.2 (2026-07-16)
==========================

New features
------------
- #711: Implements `toGraph()`` method to expressions, operations, and symbols. ``toGraph`` returns a ``graphviz.Digraph`` 
  of the underlying expression tree for inspection. For an ``Equation`` this graphs the definition of the equation and 
  for other symbols its definition. ``graphviz`` is added as an optional dependency.

Improvements in existing functionality
--------------------------------------
- #527 Add ``toDense`` and ``toValue`` to ``ImplicitSet``. ``toDense`` converts set membership into a dense numpy array of ones and zeros, and ``toValue`` returns the membership of a fully indexed set as a float.

Bug fixes
---------
- #741: Fixes a bug where creating a symbol with empty records from an empty iterable (e.g. ``[]``, ``set()``, ``range(0)``) raised a ``ValueError`` about inconsistent dimensionality. 
  Empty iterables are now accepted and produce a symbol with no records.
- #862: Fixes a bug where indexing a symbol with a set that is a superset of the declared domain raised a ``ValidationError``, even though GAMS accepts it. Domain compatibility is now checked in both directions, so both subset and superset index sets on the same domain chain are allowed (e.g. indexing ``GgRtpc(r, sub_t)`` with ``Rtpc(r, t)`` where ``sub_t`` is a subset of ``t``).

Improved documentation
----------------------
- #857: Adds a "How SDDP Works" page to the SDDP documentation: the cut algebra, the forward and backward passes, and the lower bound.

GAMSPy 1.26.1 (2026-07-09)
==========================

Improvements in existing functionality
--------------------------------------
- #858: Add ``diag`` function to ``gamspy.math`` module.
- #859: Improve the docstrings of ``gamspy.math.project`` and ``gamspy.math.aggregate`` functions.
- #860: Improve the performance of loop control structures by employing the new newOrChangedNoData option in GAMS.

Bug fixes
---------
- #856: Fix debugging level keep bug when container.addGamsCode is called. 
- #860: Fixes a false domain violation when indexing a symbol with a nested implicit set that spans multiple positions. The nested set's positions are now expanded correctly so subsequent indices stay aligned with the declared domain.

GAMSPy 1.26.0 (2026-07-06)
==========================

New features
------------
- #527: Add toDense function to implicit symbols so that indexed, sliced, transposed or permuted references can be converted to a dense array.

Bug fixes
---------
- #744: Fixes a bug where certain solve options (e.g. iteration_limit and time_limit) would incorrectly persist across subsequent model.solve() calls in case the subsequent solves do not redefine those options. These are now properly reset between solves unless explicitly specified.
- #850: Fix false negatives in domain validation in particular conditional expressions.
- #854: Revert breaking change in miro symbol column names.

Improved documentation
----------------------
- #821: Improve documentation SEO: add canonical URLs, Open Graph/Twitter card tags, an auto-generated ``sitemap.xml``, curated meta descriptions on key pages, and alt text for all images.

Miscellaneous internal changes
------------------------------
- #852: Allow nosolve licenses in GAMSPy.

GAMSPy 1.25.0 (2026-06-27)
==========================

New features
------------
- #485: ``Container.read`` now accepts a ``dict`` for ``symbol_names`` to rename symbols on read. Keys are the symbol names in the source (GDX file or container) and values are the names of the symbols to create in the container, e.g. ``m.read(path, symbol_names={"X": "A"})``.
- #813: Added the new ``gamspy.formulations.sddp`` module implementing Stochastic Dual Dynamic Programming for multi-stage stochastic LPs.

Improvements in existing functionality
--------------------------------------
- #830: Speed up frozen solves. Modifiable records are now written directly into the in-memory GAMS database (GMD), removing the intermediate GAMS Transfer container. This cuts frozen solve time by roughly 20-35% on large models.
- #849: Keep the order of expressions when it involves conditions on the left.

GAMSPy 1.24.2 (2026-06-25)
==========================

New features
------------
- #746: Allow adding elements to the universe via UniverseAlias.addElements

Bug fixes
---------
- #848: Fix missing semicolon in GAMS code added to allow control flow structures.

GAMSPy 1.24.1 (2026-06-24)
==========================

Bug fixes
---------
- #630: Fix symbol.toDense bug when the records of the symbol is None.
- #670: Fix the behavior of monitor_process_tree_memory option. Setting this option True will cause GAMSPy to record the 
  high-memory mark for the GAMS process tree and print that information at the end of the script.
- #846: Add paranthesis to the representation of negative gp.Number objects since GAMS does not support expression like 3 + -7. It must be like 3 + (-7).
- #847: Fix missing gdx file issue in control loops.

GAMSPy 1.24.0 (2026-06-17)
==========================

New features
------------
- #815: Allow providing a regex to exclude symbol comparisons in gamspy gdx diff command.
- #842: Support GAMS runtime ElseIf and Else blocks via context managers.
- #843: Support while statement of GAMS via gp.While context manager.

Improvements in existing functionality
--------------------------------------
- #811: Improve the error message in case the container is not provided in model creation.
- #822: Improve the error message in case the file does not exist in the provided path for the license file.
- #825: Load records lazily after assignments and solve statements.
- #826: Load records that come from NEOS backend lazily.
- #827: Load records that come from GAMS Engine backend lazily.
- #828: Do not immediately load records from GAMS in case the container is created with a GDX file. Load the records only when the user asks for the records.
- #829: If the installed license is a free personal license, automatically install highs, ipopt, miles, shot and reshop.

Bug fixes
---------
- #809: Show PATHNLP in the licensed solvers list in **gamspy show license** command if the license allows using PATHNLP solver.
- #819: Fixed ``gp.deserialize`` leaving the implicit attributes of deserialized ``Variable`` and ``Equation`` symbols with an empty domain.
- #824: Fix LaTeX representation of literals in symbol indices.
- #833: Fix missing paranthesis in "~symbol" operations in chained expressions.
- #839: Fix special value representation in gp.Number.

Deprecations
------------
- #825: Remove UEL, domain violation and duplicate records related functions from container.

Miscellaneous internal changes
------------------------------
- #812: Improve the typing of the 'records' argument of symbols.
- #814: Skip equation definition checks in case container.addGamsCode is used.

GAMSPy 1.23.1 (2026-05-07)
==========================

New features
------------
- #794: Allow providing symbol_names argument as a dict in container.write().
- #803: Add Gaussian Error Linear Unit (GELU) activation function.

Improvements in existing functionality
--------------------------------------
- #794: Include UELs in the gdx file generated with container.write().
  Throw deprecation warning when 'mode' argument is provided in container.write for future deprecation.
- #807: Adjusted cta.py for correct usage of GAMSPy with GAMS Connect.

Bug fixes
---------
- #802: Fixed equality sign bug in certain multi condition expressions.
- #804: Fix domain validation for SetExpression objects as domain elements.

Miscellaneous internal changes
------------------------------
- #803: Add test for GELU activation function.
- #806: Add additional tests to make sure that GTP container to GP container conversion works as expected.

GAMSPy 1.23.0 (2026-04-27)
==========================

New features
------------
- #795: Add support for RNN for TorchSequential.
- #796: Add Gated Recurrent Units (GRU) formulation.
  Add support for GRU for TorchSequential.
- #797: Support GAMS for statements via a context manager. The syntax is as follows: with gp.For(index, start, end, step, direction): ...
- #799: Implement projection and aggregation functions in gamspy.math module.

Improvements in existing functionality
--------------------------------------
- #722: Reset symbol records to its default values in case symbol.setRecords(None) is called.
- #796: Add dunder str method for all Neural network formulations.

Improved documentation
----------------------
- #798: Add a note in the documentation about the requirement of CMU serif font to generate a pdf file with model.toLatex function.

CI/CD changes
-------------
- #791: Replace pip-audit with uv audit.
- #801: Use uv trixie slim images to avoid pulling bigger images than necessary.

Miscellaneous internal changes
------------------------------
- #795: Add tests for RNN in TorchSequential formulations.
- #796: Add new tests for GRU.
  Add tests for GRU in TorchSequential formulations.

GAMSPy 1.22.0 (2026-04-09)
==========================

New features
------------
- #770: Add Recurrent Neural Networks (RNN) formulations.
- #787: Support "if" control structure of GAMS via gp.If context manager. Support "Break" and "Continue" via functions in gp.Loop.

Improvements in existing functionality
--------------------------------------
- #782: Import pandas and numpy lazily.

Bug fixes
---------
- #792: UniverseAlias.records call now returns all previously registered elements in the universe instead of the labels of all the data in the container.

Improved documentation
----------------------
- #789: Update the installation page for on-prem license server license installation.

Miscellaneous internal changes
------------------------------
- #770: Restructured neural network tests.

GAMSPy 1.21.0 (2026-03-06)
==========================

New features
------------
- #778: Support len operation on all symbols, and operations.
- #786: Support "loop" control structure of GAMS via gp.Loop context manager.

Improvements in existing functionality
--------------------------------------
- #773: Allow renaming the output of model.convert function.
- #775: Provide load_symbols explicitly when it's known in synch_with_gams calls.
- #779: Only unload the GDX library when the GAMS system directory changes.
- #783: Get rid of all suffixes if the input file to 'gamspy mps2gms' is a zip file (e.g. indus89.mps.gz). The output python file will be named indus89.py instead of indus89.mps.py.
- #785: Use model attributes to return the summary of the solve instead of parsing the trace file.

Bug fixes
---------
- #784: Mitigate the issue of one environment affecting another on the same machine with package managers that keep a global cache (e.g. pixi).

GAMSPy 1.20.0 (2026-02-18)
==========================

Improvements in existing functionality
--------------------------------------
- #765: Return FormulationResult instance for Neural Network formulations (pooling, convolution, and linear layers).
- #772: Allow specifying gdx and python files as an option in 'gamspy mps2gms' command. Add '--compress' option to 'gamspy mps2gms'.

Bug fixes
---------
- #777: Fix model attribute updates for frozen models.

Improved documentation
----------------------
- #764: Sync tabs in embed neural networks docs.
- #771: Add a FAQ entry about running model instances in MPS or LP format.

Dependencies
------------
- #774: Upgrade gamspy_base and gamsapi dependency ranges.

Miscellaneous internal changes
------------------------------
- #768: Use pytest's tmp_path for tests instead of creating temp directories manually.

GAMSPy 1.19.3 (2026-02-06)
==========================

Bug fixes
---------
- #769: Revert the commit that causes a breaking change in the behaviour of container.loadRecordsFromGdx. If a symbol in the gdx file does not already exist in the container, create it automatically.

GAMSPy 1.19.2 (2026-01-29)
==========================

Bug fixes
---------
- #766: Fix the bug in literal validation where the domain set does not have any records.

GAMSPy 1.19.1 (2026-01-28)
==========================

Bug fixes
---------
- #763: Reverts breaking change in loadRecordsFromGdx that was released in 1.19.0.

GAMSPy 1.19.0 (2026-01-27)
==========================

Improvements in existing functionality
--------------------------------------
- #763: Accept Path-like load_from argument in container.loadRecordsFromGdx function.

Bug fixes
---------
- #763: Make loadRecordsFromGdx respect .synchronize attribute of symbols.

Improved documentation
----------------------
- #752: Add more examples in API reference.

CI/CD changes
-------------
- #757: Replace pre-commit with prek.

Miscellaneous internal changes
------------------------------
- #725: Add a new example showing the usage of solution pools.
- #751: Add AGENTS.md file to guide coding agents.
- #756: Move dev, test and doc dependencies to depedency groups instead of optional dependencies.
- #758: Update the validation error message that is raised in case debugging_level is not set.

GAMSPy 1.18.4 (2026-01-10)
==========================

Improvements in existing functionality
--------------------------------------
- #747: Remove DE, GAMSCHK, LOGMIP, and ODHCPLEX from the list of licensed solvers when running gamspy show license.

Improved documentation
----------------------
- #755: Rewrite model and container user guides and improve api reference files across the board.

CI/CD changes
-------------
- #748: Automate releases on Github using GitHub Actions.
- #754: Cache uv and python downloads in the setup phase for subsequent jobs.

Miscellaneous internal changes
------------------------------
- #750: Add mcp12.py to the test models.

GAMSPy 1.18.3 (2025-12-19)
==========================

New features
------------
- #712: Integrate mps2gms to gamspy cli.

Improvements in existing functionality
--------------------------------------
- #730: Read the values of most model attributes from the trace file. Lazily read others if requested.
- #740: Improve the alignment of constraints in the result of model.toLatex call.

Bug fixes
---------
- #742: Do not perform definition valiation on MPSGE equations since they are generated on the GAMS side.
- #743: Use gp.Number instead of a Python variable in nonbinding equations of MCP models.
- #745: Retrieve universe alias name from stack in case it's not provided instead of autogenerating a name.

GAMSPy 1.18.2 (2025-12-09)
==========================

Improvements in existing functionality
--------------------------------------
- #736: Add -a shortcut for gamspy install solver --install-all-solvers command. Add -a shortcut for gamspy uninstall solver --install-all-solvers command.
- #738: Allow renaming in toLatex function. Support Greek letters in LaTeX format.

Bug fixes
---------
- #735: Remove number of miro symbols check since there might be containers with no miro symbols.
- #739: Fix evaluation of math expression where container is not available in any of the input symbols.

GAMSPy 1.18.1 (2025-12-03)
==========================

Improvements in existing functionality
--------------------------------------
- #736: Add -a shortcut for gamspy install solver --install-all-solvers command. Add -a shortcut for gamspy uninstall solver --install-all-solvers command.

Bug fixes
---------
- #735: Remove number of miro symbols check since there might be containers with no miro symbols.

GAMSPy 1.18.0 (2025-12-01)
==========================

Improvements in existing functionality
--------------------------------------
- #727: Accept the path of an existing solver options file as a valid "solver_options" argument in model.solve and container.writeSolverOptions.

Bug fixes
---------
- #728: Decouple container and socket connection to allow pickling of symbols and containers.
- #729: Fix name mapping of GAMSDict and GAMSDictMap file formats in model.convert function.
- #732: Fix model and path issues of "gamspy run miro" command on Windows.

Miscellaneous internal changes
------------------------------
- #731: Change expected type of the "output" argument to TextIO instead of TextIOWrapper in model.solve.

GAMSPy 1.17.2 (2025-11-10)
==========================

New features
------------
- #685: Add FormulationResult class for better accessibility into formulations.
- #718: Add formulation for ReLU activation function with equilibrium constraints.

Bug fixes
---------
- #723: Fix autoretrieval of python name in addX syntax.

Improved documentation
----------------------
- #685: Add docs for FormulationResult class.
- #718: Add docs for ReLU with equilibrium activation function.

GAMSPy 1.17.1 (2025-10-30)
==========================

New features
------------
- #713: Implement softplus activation function

Bug fixes
---------
- #713: Fix bug in `lse_max_sc` where order of arguments were incorrectly put.
- #719: Fix handling paths with empty spaces in model.toGams, model.toLatex and model.convert functions.

Improved documentation
----------------------
- #713: Update docs for softplus activation function.

CI/CD changes
-------------
- #714: Add a new scheduled job to automatically upgrade pre-commit dependency versions.

Miscellaneous internal changes
------------------------------
- #715: Do not install extras of gamsapi and add a direct dependency to pandas.
- #716: Add stdcge (a standard cge model) to the test suite.

GAMSPy 1.17.0 (2025-10-10)
==========================

Improvements in existing functionality
--------------------------------------
- #701: Show licensed solvers in the output of "gamspy show license"
- #703: Start using griffe to ensure backward compatibility.

Bug fixes
---------
- #668: Fix synchronization bug in expert sync mode when there are other symbols defined after setting the synchronize flag.

Improved documentation
----------------------
- #710: Add Google Collab links into examples and reorder examples for better flow.

Dependencies
------------
- #707: Replace urllib3 with requests for network calls.

Miscellaneous internal changes
------------------------------
- #566: Add indus89 to the model library.
- #709: Change the default value of 'USE_PY_VAR_NAME' to 'yes-or-autogenerate'.

GAMSPy 1.16.0 (2025-09-16)
==========================

New features
------------
- #679: Now sets with single element generated using `dim` are singleton sets.

Improvements in existing functionality
--------------------------------------
- #639: Use temporary sets instead of temporary parameters to get the result of set-based expressions.
- #690: Improve model generation speed for RandomForest and GradientBoosting.
- #698: If no indices are provided in an assignment, assume that the operation is over the whole domain.
- #699: Allow the definition of a nonbinding equation without an equality operator. GAMSPy will automatically add == 0 at the end of the expression.
- #702: Use ProxyManager in case the user specifies HTTPS_PROXY or HTTP_PROXY.

Bug fixes
---------
- #683: Fix records filtering bug for subset indices.
- #684: In model.toGams call, write aliased set to the .gms file as well in case an alias is used as a domain.

Improved documentation
----------------------
- #679: Update matrix operations document for scalar extraction and style changes.
- #692: Add Traveling Saleman Problem (TSP) in Notebook examples.
- #697: Add documentation for model types required for formulations.

Dependencies
------------
- #679: Upgrade gamspy_base and gamsapi to 51.1.0. Drop Python 3.9 support. Add Python 3.14 support.

Miscellaneous internal changes
------------------------------
- #695: .records call will return either a DataFrame or None. It will stop squeezing single rows into a float.

GAMSPy 1.15.1 (2025-08-30)
==========================

Dependencies
------------
- Upgrade gamspy_base and gamsapi to 50.4.1

New features
------------
- #642: Add RandomForest formulation.
- #655: Add GradientBoosting formulation.
- #682: - Introduce a convenience function for `tanh` in gamspy.math.activations to generate the output variable and equations.
  - Add `init_weights` parameter in `make_variable` for `Linear`, `Conv1d` and `Conv2d` formulations.

Improvements in existing functionality
--------------------------------------
- #686: Allow specifying checkout duration through gamspy retrieve command to allow checking out network licenses.

Improved documentation
----------------------
- #642: Add docs for RandomForest formulation.
- #655: Add docs for GradientBoosting formulation.
- #682: Update documentation for training NNs to showcase formulations.
- #688: Update documentation for ML formulations.

GAMSPy 1.15.0 (2025-08-14)
==========================

Dependencies
------------
- Upgrade gamspy_base and gamsapi to 50.4.0

New features
------------
- #653: Allow bulk setRecords via Container.setRecords function.
- #680: Add formulation for Leaky ReLU activation function.

Improvements in existing functionality
--------------------------------------
- #681: Allow redirecting generateGamsString output to a file.
  Generate unique gdx files for each execution if the debugging level is set to "keep".
  Implement precedence and associativity to decrease number of paranthesis.

Bug fixes
---------
- #674: Fix the bug that causes solve link option of one model to propagate to another model.

Improved documentation
----------------------
- #680: Minor docs fix and add docs fix for Leaky ReLU activation function.

Miscellaneous internal changes
------------------------------
- #450: Add a new model (tsp) to the model library.

GAMSPy 1.14.0 (2025-08-04)
==========================

Dependencies
------------
- #677: Upgrade gamspy_base and gamsapi to 50.3.0

Miscellaneous internal changes
------------------------------
- #450: Add a new model (tsp) to the model library.

Documentation
-------------
- #669: Set profile option to 1 in the example that shows how to set profile file.


GAMSPy 1.13.0 (2025-07-15)
==========================

New features
------------
- #616: Implement container.writeSolverOptions to write solver option files to the working directory.
- #654: Implemented `TorchSequential` convenience formulation for embedding Sequential layers into GAMSPy.

Improvements in existing functionality
--------------------------------------
- #658: Add a gamspy option to disable solver validation. Useful for solvers that are added via gamsconfig.yaml.
- #659: Allow server and port specification for on-prem license servers.
- #660: Add `DROP_DOMAIN_VIOLATIONS` option.

Bug fixes
---------
- #657: Unbounded input in the RegressionTree caused the value of M to become `infinity`. To prevent this, limit M to 1e10.
- #663: Fix duplicate domain name issue in the MIRO contract.
  Fix symbol declaration without records for miro apps.
- #665: Allow PathLike objects for loadpoint option.
- #666: Fix set attributes records call.
- #667: Fix the bug in expert sync mode due to missing attribute.

Improved documentation
----------------------
- #654: Added docs for `TorchSequential` formulation.

GAMSPy 1.12.1 (2025-07-07)
==========================

Improvements in existing functionality
--------------------------------------
- #658: Add a gamspy option to disable solver validation. Useful for solvers that are added via gamsconfig.yaml.
- #659: Allow server and port specification for on-prem license servers.
- #660: Add `DROP_DOMAIN_VIOLATIONS` option.

Bug fixes
---------
- #657: Unbounded input in the RegressionTree caused the value of M to become `infinity`. To prevent this, limit M to 1e10.
- #663: Fix duplicate domain name issue in the MIRO contract.
  Fix symbol declaration without records for miro apps.

GAMSPy 1.12.0 (2025-06-21)
==========================

New features
------------
- #579: Add Decision Tree formulation.
- #637: Add Conv1d formulation.

Improvements in existing functionality
--------------------------------------
- #561: Allow args and kwargs for gamspy scripts for miro applications.
- #645: Accept os.PathLike objects as load from argument of Container.
- #646: Allow providing an explicit path to the license file.
- #648: Improve static typing.

Improved documentation
----------------------
- #579: Add classic machine learning formulations to the documentation.
- #637: Add docs for Conv1d formulation.

GAMSPy 1.11.1 (2025-06-03)
==========================

Improvements in existing functionality
--------------------------------------
- #611: Allow users to create GAMSPy options from a dictionary of GAMS options.
- #640: Add "append_to_log_file" option to allow appending to the log file.

Bug fixes
---------
- #641: Fix the overload of the unary magic function.
- #643: Escape underscores in latex representation to support symbol names with underscores.

GAMSPy 1.11.0 (2025-05-16)
==========================

New features
------------
- #607: Allow evaluation of expression on the fly without requiring an explicit assignment statement to a parameter.

Bug fixes
---------
- #608: Fix literal bug in latex representation of implicit symbols.
- #633: Incrementally build model declaration to avoid input line length limitation (80000 characters).
- #638: Fix the bug that occurs when "gamspy probe -h" runs.

Improved documentation
----------------------
- #614: Add developer guide to the documentation.

CI/CD changes
-------------
- #631: Add tests for Linux arm64. Add a new marker called "requires_license" to separate tests that require a license to run.

GAMSPy 1.10.0 (2025-04-30)
==========================

New features
------------
- #599: Allow renaming on ``container.loadRecordsFromGdx`` function call.
- #601: Allow users to disable all validation via ``gp.set_options({"VALIDATION": 0})``.

Improvements in existing functionality
--------------------------------------
- #594: Add GAMSPyJacobian file format for the convert function.
- #612: Raise a validation error in case an automatically named symbol is used in an equation of an EMP model. Use base64 auto-generated names instead of plain uuid.uuid4 names.
- #613: Improve the error message of undefined scalar equations.
- #615: Remove duplicate conopt entries in gamspy list solvers cli command and add utils.getInstallableSolvers function.
- #617: Cast the type of objective value, num equations, num variables, and solver time in the summary dataframe.
- #623: Improve the error message in case the user does not have an internet connection or the PyPI server are down.
- #624: Allow .records call on implicit variables and equations.

Bug fixes
---------
- #625: Overload __eq__ and __ne__ magic functions of the Number class to ensure the order is correct in expressions.
- #626: Fix the bug in the filtering of a single record in non-level attributes of a variable (lo, up, marginal, scale).
- #629: Allow record filtering over eq.range, eq.slacklo, eq.slackup, eq.slack, and eq.infeas attributes.

Improved documentation
----------------------
- #602: Use towncrier to automate changelog creation and avoid marge conflicts in the changelog file.

GAMSPy 1.9.0
============

General
-------
- Validate solver options for most of the solvers. It can be disable through VALIDATE_SOLVER_OPTIONS option.
- get the value of objective estimation and the number of nodes used after frozen solves
- Add description argument for model objects.
- Make GAMSPy symbols non-iterable.
- Inherit output argument from the container in solve function if the output argument is not specified.
- Start the renaming process (deprecation) of model_instance_options to freeze_options. GAMSPy 1.9.0 will throw a warning. GAMSPy 1.10.0 will throw an exception, and GAMSPy 1.11.0 will remove model_instance_options altogether.
- Fix sense=feasibility bug of frozen models. 
- Rename ModelInstanceOptions to FreezeOptions and add a warning for the usage of ModelInstanceOptions.
- Add model.convert function to allow converting a GAMSPy model instance to different file formats.
- Fix sense=feasibility bug of frozen models.
- Fix static code analysis errors.
- Do not validate equation definitions in case the container was restarted from a save file (.g00 file).
- Propagate the output option of the container to `model.freeze`.
- Raise warning in case the frozen solve is interrupted.
- Improve the performance of symbol declarations without any records and declaration of 0 dimensional symbols with records.

Documentation
-------------
- Add additional instructions to deploy a GAMSPy/GAMS MIRO model.
- Fix name mismatch between the argument name and the docstring of loadRecordsFromGdx function.

Testing
-------
- Run all pre-commit hooks instead of running selectively.

GAMSPy 1.8.0
============

General
-------
- Improve the performance of frozen solves.
- Add support for new equation, variable matching syntax for MCP models.
- Ignore empty and newlines in the existing solvers file.
- Use finalizers instead of __del__.
- Cache solver capabilities, default solvers and installed solvers to speed up solver validation.
- Fix the bug in the case of multiple frozen models in one container.
- Perform pip audit check in the pipeline instead of pre-commit.
- Upgrade gamspy_base and gamsapi dependencies.

Documentation
-------------
- Add `Examples` section under `Machine Learning` documentation.
- Add a Thermal Reformer example demonstrating neural network surrogate modeling.

Testing
-------
- Fix the issue of mac jobs deleting each others environments.

GAMSPy 1.7.0
============

General
-------
- Allow container serialization/deserialization.
- Support an alternative syntax for operations. For example, x.sum() is equivalent to Sum(x.domain, x[x.domain]).
- Fix a bug when starting from a GAMS restart file.
- Allow propagating bounds of the output in `Conv2D` class.
- Introduce `name_prefix` option to NN formulations for ease of debugging.

Documentation
-------------
- Add a section in FAQ about the compatibiltiy issues of the Python interpreter from the Microsoft Store.
- Fix minor issue in embedding Neural Network documentation.

Testing
-------
- Enforce the order of tests. Run unit tests first, and model library tests last.
- Use spawn method for multiprocessing to avoid possible deadlocks with fork method.

GAMSPy 1.6.0
============

General
-------
- Upgrade pre-commit dependencies.
- Enhance bound propagation for `AvgPool2d` class.
- Allow adding debug options to Options objects.
- Allow starting from a GAMS restart file.
- Allow registering metadata to symbols via `symbol._metadata` attribute.
- Fix solver option format of HIGHS, SHOT, SOPLEX and SCIP.
- Allow dumping gams state on `.toGams` call.
- Allow indexing into symbols with integers.
- Add `bypass_solver`, `cutoff`, and `default_point` options.
- Replace conda, pip and virtualenv with uv in ci pipelines.
- Add --use-uv option to allow solver downloads with uv.
- Provide ssl context explicitly for NEOS backend.
- Add configurable options via set_options and get_option.
- Fix bug in an edge case of the vector-matrix multiplication.

Testing
-------
- Add an lp and a qcp benchmark for performance comparison.

Documentation
-------------
- Add CNNs to embedding Neural Network documentation.

GAMSPy 1.5.1
============

General
-------
- Fix the bugs in dynamic set assignments.
- Rewrite parts of GAMS Control API.
- Fix debugging level bug of NEOS backend.
- Fix license issue of big models that are solved with frozen solve.
- Allow loadRecordsFromGdx to domain forward.
- Enhance bound propagation for `MaxPool2d` and `MinPool2d` classes.

Testing
-------
- Add bound propagation tests for `MaxPool2d` and `MinPool2d` classes.

Documentation
-------------
- Update embedding Neural Network documentation.

GAMSPy 1.5.0
============

General
-------
- Fix implicit parameter validation bug.
- Migrate GAMSPy CLI to Typer.
- Threads can now create a container since we register the signal only to the main thread.
- Fix solver options bug in frozen solve.
- Synchronize after read.
- Upgrade gamspy_base and gamsapi dependencies.
- Add `--checkout-duration` and `--renew` options to `gamspy install license`.

Testing
-------
- Lower the number of dices in the interrupt test and put a time limit to the solve.
- Add tests for piecewise linear functions.

Documentation
-------------
- Install dependencies in the first cell of the example transportation notebook.
- Add Formulations page to list piecewise linear functions and nn formulations.

GAMSPy 1.4.0
============

General
-------
- Resolve static code analysis issues to improve code quality.
- Return the value as a float if the given domain sets are all literals.
- Add an automation script to update pyproject.toml, switcher, version test, and the release notes.
- Allow propagating bounds of the output in the Linear class.
- Allow GAMS to find the available port and connect to it.
- Upgrade gamspy_base and gamsapi dependencies.

Testing
-------
- Set COVERAGE_CORE to sysmon to make use of the new sys.monitoring package in Python.

Documentation
-------------
- Add an example demonstrating how to solve the Minimum Cost Multi-Commodity Flow Problem using Column Generation in GAMSPy.
- Remove non-negative variable type from the docs.
- Add plausible.js for analytics.
- Minor update in embedding nn documentation.
- Add descriptions and example code to formulations documentation.


GAMSPy 1.3.1
============

General
-------
- Fix the bug in equality type traversal. Use post-traversal instead of in-order traversal.

GAMSPy 1.3.0
============

General
-------
- Change the way to show limited variables in latex file.
- Overload __rpower__ for operables.
- Support __neg__ overload for Card and Ord operations.
- Fix the bug in new lag/lead syntax.
- Add a verification step for working directory path length.
- Add `map_value` function to the math library.
- Allow conditioning on conditions.
- Upgrade gamspy_base and gamsapi dependencies. 

Documentation
-------------
- Add a section for limited variables. 
- Add an example that shows how to read from another Container.

GAMSPy 1.2.0
============

General
-------
- Fix non-zero return code issue in case there is an error in the script. In case the return code is non-zero, GAMSPy will not launch GAMS MIRO.
- Fix the behaviour of CTRL+C. 
- Allow alternative `set +/- n` syntax for lead and lag operations. 
- Upgrade gamspy_base and gamsapi dependencies.
- Expose the filename and the line number of the solve to the listing file.
- Improve the performance of `load_from` argument of Container.

Testing
-------
- Add a new performance test which compares the performance of GAMS Transfer read and GAMSPy read.

Documentation
-------------
- Add a favicon.

GAMSPy 1.1.0
============

General
-------
- Allow printing the records of variable/equation attributes with a print(variable.attribute[domain].records) syntax.
- Allow printing the records of a subset of a parameter with print(parameter['literal'].records) syntax.
- Allow printing the records of a subset of a set with print(set['literal'].records) syntax.
- Update variable/equation attribute domains on addGamsCode call.
- Show log file instead of listing file on solve statements with NEOS backend.
- Add Linear layer formulation
- Fix minor bug of domain conflict in batched matrix multiplication
- Improve the error messages of the thrown exceptions in case the user provide a model option at Container creation time.
- Do not allow models with the same name to override each other.

Testing
-------
- Fix race conditions in the pipeline.
- Remove redundant setRecords in gapmin.py example.
- Add sq.py model to the test model suite.
- Update hansmge model.
- Fix lower bound in reshop model.
- Add tests for the Linear layer
- Add a script to measure the overhead of GAMSPy and Python in general for each model in the model library.

Documentation
-------------
- Add documentation for the Linear layer

GAMSPy 1.0.4
============

General
-------
- Do not create a GDX file when it's not necessary. 
- Do not carry solver options from the previous solve to the new solve.
- Fix toGams bug of MathOp symbols.
- Use symbol< syntax of GAMS to handle domain forwarding.
- Add "same" and "valid" options for Conv2d padding.
- Update dependencies. gamspy_base -> 48.1.1 and gamsapi -> 48.1.0.
- Make minimum supported Python version 3.9 and add support for Python 3.13.

Documentation
-------------
- Fix documented type of model.solve_status.
- Add num_equations attribute to the model page of user guide.
- Add synchronization docs to reference api.

Testing
-------
- Add one to one comparison tests with reference files in toGams tests.
- Add tests for "same" and "valid" padding options of Conv2d.

GAMSPy 1.0.3
============

General
-------
- Fix solver installation bug in case of a solver installation before the license installation.
- Fix the validation bug on multiple operations in a row.
- Fix set attribute comparison bug.

Testing
-------
- Remove leftover files after running all tests.

GAMSPy 1.0.2
============

General
-------
- Validate whether the solver is installed only for local backend.
- Change the default value of sense to Sense.FEASIBILITY.
- Support output in Container constructor.
- Fix debugging_level bug.
- Add additional checks for the validity of the license.
- Allow generateGamsString function only if the debugging level is set to "keep".
- Fix socket communication issue on license error.
- Distinguish GamspyException from FatalError. The user might catch GamspyException and continue but FatalError should never be caught.
- Fix singleton assignment bug.
- Allow an alternative syntax for variable/equation attributes (e.g. b[t].stage = 30).
- Add support for MaxPool2d/MinPool2d/AvgPool2d.
- Add support for flatten_dims for flattening n domains into 1 domain.
- Show class members groupwise in the table of contents (first methods, then properties). 
- Use the new license server endpoint to verify the license type.
- Don't do extra unnecessary GAMSPy to GAMS synch after addGamsCode.
- Fix incorrect domain information of symbols created by addGamsCode 
- Fix network license issue on NEOS Server.
- Replace non-utf8 bytes of stdout.

Testing
-------
- Remove license uninstall test to avoid crashing parallel tests on the same machine.
- Add tests for the generated solve strings for different type of problems.
- Add a test for Container output argument.
- Add tests for debugging_level.
- Add tests to verify the validity of the license.
- Add memory check script for the performance CI step.
- Add tests for the alternative syntax for variable/equation attributes.
- Add tests for pooling layers and flatten_dims

Documentation
-------------
- Fix broken links in the documentation.
- Add a ci step to check doc links.
- Improve the wording of debugging document.
- Add pooling and flatten_dims docs.

GAMSPy 1.0.1
============

General
-------
- Fix frozen solve with non-scalar symbols.
- Fix the definition update problem while redefining an equation with definition argument.
- Introduce default directories to keep license information on upgrade.
- Add --existing-solvers and --install-all-solvers options for gamspy install solver.
- Add --uninstall-all-solvers option for gamspy uninstall solver.
- Show license path on gamspy show license command.
- Simplify the implementation of the copy container operation.
- Add Conv2d formulation for convenience
- Map GAMSPy problem types to NEOS problem types before sending the job.
- Upgrade gamspy_base and gamsapi versions to 47.6.0. 

Testing
-------
- Add test for the frozen solve with non-scalar symbols.
- Add a test to verify the behaviour of equation redefinition with definition argument.
- Test the usage of a license that is in one of the default paths.
- Fix the issue related to reading equation records from a gdx file.
- Add tests to verify the records after reading them from a gdx file.
- Add tests for installing/uninstalling solvers.
- Add tests to verify correctness of Conv2d formulation
- Add a test to verify GAMSPy -> NEOS mapping.
- Add an execution error test.

Documentation
-------------
- Update the documentation of install/uninstall command line arguments.
- Add a section for NN formulations

GAMSPy 1.0.0
============

General
-------
- Fix starting from a loadpoint for GAMS Engine backend.
- Fix solver options issue for GAMS Engine backend.
- Fix solver options issue for NEOS backend.
- Support external equation for GAMS Engine backend.
- Change the behaviour of expert synch mode.
- Update quick start guide with latex to pdf output.
- Fix quote issue in paths.
- Activation functions now return added equations as well.
- skip_intrinsic option added for log_softmax.
- Allow installing/uninstalling multiple solvers at once.
- Make miro_protect an option.
- Show a better help message on gamspy -h command.
- Fix missing links in api reference.
- Set default problem type as MIP instead of LP.
- Allow UniverseAlias in assignments.
- Add performance ci step to check model generation time difference.
- Update gamspy_base and gamsapi to 47.5.0.

Documentation
-------------
- Add a warning about the manipulation of records via .records. 
- Fix model attribute return type.

Testing
-------
- Add sat problem to the example models.

GAMSPy 0.14.7
=============

General
-------
- Include variable infeasibilities in model.computeInfeasibilities().
- Remove cone equation type.
- Fix empty space issue in paths.

Documentation
-------------
- Add gamspy probe and gamspy retrieve to the cli reference page.
- Fix typo in miro docs.

GAMSPy 0.14.6
=============

General
-------
- Fix GAMS Engine get_logs return values according to the status code.
- Allow explicit port definition via environment variable to communicate with GAMS. 
- Replace GamsWorkspace with GAMSPy workspace implementation.
- Remove unnecessary validation for system_directory.
- Better formatting for gamspy list solvers and gamspy list solvers -a.
- Change the structure installing licenses on offline machines.
- Fix UniverseAlias bug.
- Check standard locations for GAMS MIRO.
- Simplify toLatex output.
- Make name optional for addX syntax of adding symbols.
- Add __mod__ overload for all operables.
- Fix domain forwarding issue when trying to forward records to the same set.
- Do not convert eps to zero by default.
- Add Sand and Sor operations.
- Ensure that external equations contain == operation.

Testing
-------
- Use the Container that is created in the setup phase instead of creating a new one.
- Remove unnecessary init files in tests.
- Add a test for invalid port.
- Explicitly close the Container for jobs executed by ProcessPoolExecutor.
- Add a test for long running jobs with network license.
- Add tests for gamspy probe and gamspy retrieve license.
- Add test to use UniverseAlias object as domain.
- Add tests to verify that symbol creation with no name is possible.

Documentation
-------------
- Add what is gamspy page to docs.
- Update indexing docs.
- Add a link to model library on the landing page.
- Encourage the use of the Discourse platform instead of sending direct emails to gamspy@gams.com. 
- Add instructions on how to install a license on an offline machine.
- Update what is gamspy page model example.
- Change the order of symbol declaration and data specification in the quick start guide.
- Add equation listing, variable listing, and interoperabiltiy sections to quick start guide.
- Add gamspy.exceptions to the api reference.
- Change the order of indexing, lag-lead operations, ord-card operations and number.
- Add gamspy.NeosClient to the api reference.
- Add model attributes to docstring.

GAMSPy 0.14.5
=============

General
-------
- Retry login with exponential backoff in GAMS Engine backend.
- Allow to set all model attributes that can be set before solve in GAMS.
- Fix equation listing, variable listing parsing when listing file is specified.

Testing
-------
- Use contextmanager to create atomic conda environments.
- Add tests for model attribute options.

Documentation
-------------
- Fix links in the api reference.
- Add an example that shows how to embed NN to an optimization problem.

GAMSPy 0.14.4
=============

General
-------
- Add container.in_miro flag to selectively load data.
- Parse error message after verifying the return code for engine backend.
- Fix the behaviour of Model if it's declared twice with objective function.
- Update the error message of license error.
- Fix output stream validation.
- Fix exception on solve in case listing file is specified.
- Add external equations support.
- Do not raise exception in case GAMS Engine returns 308 on get_logs call.

Testing
-------
- Add test for container.in_miro flag.
- Add tests to simulate Jupyter Notebook behaviour.
- Remove system_directory for tests.
- Add a test which specifies the listing file and fails because the license does not allow to run the model.
- Add tests for external equations support.
- Add traffic model to the model library.

Documentation
-------------
- Document in_miro flag.
- Add docstring for setBaseEqual.
- Add section "External Equations" under Advanced documentation.
- Add section "Extrinsic Functions" under Advanced documentation.

GAMSPy 0.14.3
=============

General
-------
- Add getEquationListing function to be able to inspect generated equations.
- Add infeasibility threshold filter for equation listings.
- Add getVariableListing function to be able to inspect generated variables.

Testing
-------
- Add tests for getEquationListing function.
- Add tests for getVariableListing function.
- Test infeasibility threshold.

Documentation
-------------
- Add docs for getEquationListing.
- Add docs for getVariableListing.

GAMSPy 0.14.2
=============

General
-------
- Add generate_name_dict option.
- Disable solution report by default.
- Fix the order of equations in toGams utility.
- Allow options in toGams.
- Add loadpoint option to start from a solution.
- Upgrade gamspy_base and gamsapi to 47.4.0.

GAMSPy 0.14.1
=============

General
-------
- Add SOS1 ReLU implementation.
- Add __repr__ to all GAMSPy language constructs for better debugging.
- Give a warning in case the domain is not initialized by the time there is an attribute assigment.
- Allow indexing on alias symbols.
- Add reference_file option.
- Add selective loading for solve statements.
- Change default port to communicate with license server to 443.
- Fix installing licenses from a path.

Documentation
-------------
- Add API docs for SOS1 ReLU implementation.
- Explain the working directory - debugging level relationship.

Testing
-------
- Add tests for SOS1 ReLU implementation.
- Shorten attribute assignments in model library (variable.l[...] = ... -> variable.l = ...).
- Add tests for indexing on alias symbols.
- Test selective loading for solve statements.
- Add new install license tests.
- Add a new model (coex) to the model library.


GAMSPy 0.14.0
=============

General
-------
- Introduce matrix multiplication operator `@`.
- Add most common activation functions for machine learning.
- Improve domain checking.
- Write division with frac in toLatex function.
- Allow specifying port for the communication with GAMS license server with --port argument of GAMSPy CLI.

Documentation
-------------
- Add GAMSPy and Machine Learning section.
- Add ML examples.
- Give more information about the restrictions of frozen solve.

Testing
-------
- Add tests for different cases of matrix multiplication.
- Add tests for activation functions.
- Add tests for domain checking.
- Shorten refrigerator example model by folding repetitive code into loops.


GAMSPy 0.13.7
=============

General
-------
- Support .where syntax for Card and Ord.
- Return condition on where operations on the right instead of expression.
- Support custom streams for output redirection.
- Catch set is already under control errors early.

Documentation
-------------
- Fix docstring of the Card operation.
- Add warning about non-professional licenses in addGamsCode docstring.
- Add an example to show how to redirect output to a custom stream.

Testing
-------
- Add tests for .where syntax for Card and Ord.
- Add tests to catch set is already under control errors.
- Add a test which redirects output to a custom stream.

GAMSPy 0.13.6
=============

General
-------
- Make all file read and writes with utf-8 encoding.
- Fix model instance record columns.
- Allow all iterables for equations argument of model.
- Fix the bug in socket connection messages.

Testing
-------
- Add a test to verify the columns of symbols in model instance solves.
- Test set difference for model equations argument.

GAMSPy 0.13.5
=============

General
-------
- Make trace file name dynamic to avoid race condition on parallel runs.
- Fix log options for GAMS Engine backend.
- Initial support for GAMSPy to Latex.
- Generate solver options file under container working directory instead of current directory.
- Fix implicit set issues for toGams function.

Documentation
-------------
- Add links to the api reference for symbols and functions mentioned in the documentation.
- Minor documentation corrections.

Testing
-------
- Logout from GAMS Engine only on Python 3.12 to avoid unauthorized calls on parallel jobs.
- Add tests to verify the behaviour of different logoption values.
- Add tests for GAMSPy to Latex.

GAMSPy 0.13.4
=============

General
-------
- Fix hanging issue on Windows for GAMS Engine backend.
- Refactor toGams converter.
- Fix solver options file path bug.

Testing
-------
- Add more tests for GAMS MIRO.

GAMSPy 0.13.3
=============

General
-------
- Change default solvers to 'CONOPT', 'CONVERT', 'CPLEX', 'GUSS', 'IPOPT', 'IPOPTH', 'KESTREL', 'NLPEC', 'PATH', and 'SHOT'
- Fix the version of gamspy_base when "gamspy update" command is being executed.
- Fix the order issue for Alias in toGams function.
- Add exponential backoff for GAMS Engine logout api.
- Add symbol validation for Ord operation.

Testing
-------
- Update model library tests according to the new default solvers.
- Add a test to verify that modifiable symbols cannot be in conditions for model instance runs.
- Add new tests for symbol validation.

GAMSPy 0.13.2
=============

General
-------
- Set the records of objective value in model instance solves. 
- Allow using an environment variable to set the GAMS system directory (given environment variable will override the system directory even if the user provides a system directory argument to Container).
- Use gdxSymbols commandline option instead of manually marking symbols dirty.
- Add memory_tick_interval, monitor_process_tree_memory, and profile_file options.
- Change the way to generate GAMS model from a GAMSPy model.
- Remove import_symbols argument for addGamsCode since it is not needed anymore.

Documentation
-------------
- Redirect model library page to gamspy-examples Github repo.
- Update toGams docs.
- Update doctest of addGamsCode.

Testing
-------
- Add model instance tests that check the objective value.
- Update system directory test to adjust to the environment variable support.
- Add tests for profiling options.

GAMSPy 0.13.1
=============

General
-------
- Support output redirection for NEOS backend.
- Support GAMSPy to GAMS automatic conversion.
- Add support for old way of installing a license. 

Documentation
-------------
- Update model documentation to show how to redirect NEOS output to a file.
- Add examples to all public functions in API Reference.

Testing
-------
- Add a new model (knapsack) to the model library.

GAMSPy 0.13.0
=============

General
-------
- Communicate with GAMS executable via socket instead of spawning a new job everytime.

Documentation
-------------
- Adjust debugging page according to the new .gms generation rules.
- Update installation page to adjust to the new licensing scheme.

Testing
-------
- Add new tests to verify correct license installation and listing solvers.

GAMSPy 0.12.7
=============

General
-------
- Fix equation/variable listing bug.
- Exclude autogen statements in generateGamsString raw.
- Upgrade gamspy_base and gamsapi versions to 47.1.0.
- Fix parameter equality bug in equations.
- Set upper bound of numpy version below 2 until gamsapi supports it.

Documentation
-------------
- Fix the alignment of code section in debugging page.

Testing
-------
- Add test to verify the correctness of parameter equality in equations.

GAMSPy 0.12.6
=============

General
-------
- Do not open gdx file in case there is nothing to load.
- Fix solver capability check bug.
- Enable explicit expert synchronization for symbols.
- Fix dist function in math package.
Testing
- Adapt generateGamsString tests to new the gdx load logic. 
- Add test for the solver capability bug.
- Test explicit expert synchronization for symbols.

GAMSPy 0.12.5
=============

General
-------
- Do not pick the default solver if the given solver is not compatible with the problem type.
- Add extrinsic function support.
- Expose addGamsCode to user.
- Refactor the underlying implementation of options.
- Show better error messages.
- Fix number of arguments that log_gamma takes.
- Rename getStatement to getDeclaration.

Testing
-------
- Add tests for extrinsic functions.
- Test whether the given solver is capable of solving the problem type.
- Add an addGamsCode test for each problem type. 
- Test Jupyter Notebooks in docs automatically.
- update log option tests.

Documentation
-------------
- Remove unnecessary GTP functions from documentation
- Add a doctest for addGamsCode.
- Update the documentation on generating log files.

GAMSPy 0.12.4
=============

General
-------
- Add checks on model name.
- Adjust when to throw an exception and when to throw a warning for different SolveStatus values.
- Make autogenerated model attribute symbol names independent of the model name.
- Do not allow expressions and symbols to be used as truth values.
- Add deprecation message for getStatement and expose getDeclaration and getDefinition.
- Override __repr__ and __str__ of Container.
- Synchronize gamspy_base and gamsapi versions.

Testing
-------
- Test invalid model names.
- Add tests for expressions and symbols that are used as truth values.
- Add tests for __repr__ and __str__ of Container.

GAMSPy 0.12.3
=============

General
-------
- Set log and listing file option relative to os.cwd instead of workspace.working_directory.
- Simplify expression generation and fix incorrect expression data. 
- Add logoption=4.
- Add show_raw option to the generateGamsString function.

Testing
-------
- Test relative path for listing file and log file creation options.
- Update log option tests.
- Add new tests for generateGamString.

Documentation
-------------
- Remove the remnants of .definition and .assignment syntax from documentation.
- Fix the example in gamspy for gams users.
- Add notes about the equivalent operation in GAMS to .where syntax in GAMSPy.
- Update the documentation for debugging with generateGamsString.

GAMSPy 0.12.2
=============

General
-------
- Add infeasibility_tolerance as a model attribute.
- Make urllib3 a true dependency instead of an optional one.
- Do not suppress compiler listing by default.
- Improve the performance of model attribute loading.
- Load miro input symbols once.
- Fix license path for model instance.

Documentation
-------------
- Add documentation about solver specific infeasibility options.

GAMSPy 0.12.1
=============

General
-------
- Fix dataframe column names of GAMS MIRO input tables.
- Catch solve status errors and throw necessary exceptions.
- __pow__ returns sqrt instead of rPower if the exponent is 0.5.
- Deprecate delayed_execution mode.
- Replace pylint, flake8 and black with ruff.
- Implement /api/auth -> post, /api/auth/login -> post and /api/auth/logout -> post for GAMS Engine.
- Allow dumping log file to arbitrary path.
- Allow dumping listing file to arbitrary path.
- Allow dumping gdx file to arbitrary path.
- Disallow equation definitions without any equality sign.
- Add calculate_infeasibilities function for variables, equations and models.
- Add 'gamspy show license', and 'gamspy show base' commands.
- Replace __del__ with atexit.register function.

Testing
-------
- Replace cta PandasExcelReader and PandasExcelWriter with new ExcelReader and ExcelWriter from GAMS Connect correspondingly. 
- Add a new model (Nurses) to the model library and the Notebook examples.
- Add an AC optimal power flow (ACOPF) model to the model library.
- Add a test to verify the generated string for power where the exponent is 0.5.
- Add tests for /api/auth.
- Add a test for creating log file with arbitrary name.
- Add a test for creating lst file with arbitrary name.
- Add a test for creating gdx file with arbitrary name.
- Add tests for infeasibility calculations.

Documentation
-------------
- Remove FAQ about Google Colab (it is resolved) and add FAQ about Windows Defender.
- Remove documentation for delayed execution mode.
- Add an example for providing solver options.
- Document CLI for gamspy show commands.

GAMSPy 0.12.0
=============

General
-------
- Implement GAMS MIRO integration.
- Update minimum gamsapi and gamspy_base version to 46.1.0.

Testing
-------
- Add tests for GAMS MIRO.

Documentation
-------------
- Add documentation of GAMS MIRO integration.
  
GAMSPy 0.11.10
==============

General
-------
- Adapt debugging level to GAMS 46 debugging levels.
- Adapt getInstalledSolvers to renaming of SCENSOLVER

Testing
-------
- Add test for GAMS Engine extra model files with incorrect relative path.
- Update the results of model instance tests (CONOPT3 -> CONOPT4).

GAMSPy 0.11.9
=============

General
-------
- Fix relative path issue of GAMS Engine backend.
- Use $loadDC instead of $load to better catch domain violations.
- Bypass constructor while creating a Container copy.
- Do not execute_unload in case there is no dirty symbols to unload.
- Update the behavior of `gamspy install/uninstall license`.
- Implement GAMS Engine Client and consolidate NeosClient and EngineClient into one argument in solve.
- Fix finding variables to mark in power and sameAs operations.

Testing
-------
- Add test for GAMS Engine extra model files with incorrect relative path.
- Add tests for new GAMS Engine Client.
- Add a test to catch domain violation.
- Remove declaration of objective variables and functions and add the equations into Python variables.
- Add a new test to verify the license installation/uninstallation behavior.
- Add a test to find variables in power operation.

Documentation
-------------
- Add a note in model documentation to warn about relative path requirement of GAMS Engine.
- Add documentation for solving models asynchronously with GAMS Engine.
- Modify model library table generation script to add more information and better table styling.

GAMSPy 0.11.8
=============

General
-------
- Allow assigning VariableType enum or EquationType enum as an attribute after object creation for Equation and Variable.
- Fix running twice on symbol declaration with records
- Return better error messages for incorrectly provided solver, options, and output arguments.
- Fix missing uels_on_axes argument in setRecords.
- Start using pylint to improve code quality.

Testing
-------
- Add tests for assigning type to Variable and Equation after creation.
- Add models information at the top of each model's docstring.
- Add tests for setRecords with uels on axes.

Documentation
-------------
- Add docs for translating GAMS Macros to GAMSPy.

GAMSPy 0.11.7
=============

General
-------
- Implement GAMS MIRO integration.
- Allow variable/equation attribute assignment without any index.
- Run GAMS on symbol declaration and setRecords.
- Add debugging_level argument to Container.
- Performance improvements (~25-30%).

Testing
-------
- Add tests for GAMS MIRO.
- Test scalar variable/equation assignment without any index.
- Test uel order.

Documentation
-------------
- Add documentation of GAMS MIRO integration.
- Document assigning to scalar variable/equation.
- Update documentation of frozen solve (model instance in GAMS). 
- Add documentation for debugging levels.

GAMSPy 0.11.6
=============

General
-------
- Support slices for indexing.
- Fix unary operator for expressions
- Fixes SpecialValues bug in expressions.
- Fix the bug for nonbinding equations.
- Fix discovery of variables in math operations.
- Fix literal while checking for domain validation.

Testing
-------
- Add tests for slicing and ellipsis.
- Add tests for unary operator applied to expressions.
- Add tests to verify the correctness of SpecialValues in expressions.
- Add more tests for nonbinding equations.

Documentation
-------------
- Document indexing with slices and ellipsis.


GAMSPy 0.11.5
=============

General
-------
- Verify dimensionality of the symbol and the given indices to provide better error messages.
- Allow Model object to also accept tuple of equations.
- List available and installed solvers in alphabetically sorted order.
- Fix adding autogenerated equations twice. 
- Generate unique names for the autogenerated variables and equations.
- Add __str__ and __repr__ to Model.
- Allow literals in sameAs operation.
- Make Number operable.
- Add more data validation functions.
- Clear autogenerated symbols from the container if there is an exception.
- Fix Alias bug while preparing modified symbols list.

Testing
-------
- Add tests to check if incompatible dimensionality throws exception.
- Test validation errors.
- Allow providing system directory for the tests via environment variable.

Documentation
-------------
- Add documentation for `matches` argument of Model.


GAMSPy 0.11.4
=============

General
-------
- Expose GTP special values via gp.SpecialValues
- Fix NEOS bug when the previous workfile comes from another backend.
- Optimize read function of Container by assigning the symbols' attributes directly while casting.
- Remove autogenerated variable and equation from Container after each solve.
- Recover dirty and modified states if the write is invoked by the user.
- Do not expose cast_to_gamspy to user.
- Abstract backends to allow easier extension.
- Add compress, mode, eps_to_zero arguments to write
- Add load_records, mode, and encoding arguments to read

Documentation
-------------
- Fix Variable attribute assignments in user guide.
- Add more examples in docstrings.
- Add docs for collecting the results of non-blocking NEOS Server solves.

Testing
-------
- Test the special value usage in assignments for Parameter, ImplicitParameter and Operation (Sum, Smax, Smin, Product).
- Add hansmpsge model to the model library.
- Add tests for the new arguments of write
- Add tests for the new arguments of read


GAMSPy 0.11.3
=============

General
-------
- Fix setRecords bug
- Run after an equation is defined

Testing
-------
- Fix incorrect order of setRecords in gapmin model
- Fix domain violation in the unit tests revealed by the execution of 
  equation definitions in immediate mode.
- Use gams_math.sqr instead of custom sqr function in tests.


GAMSPy 0.11.2
=============

General
-------
- Fix the bug in writing only modified symbols.
- Return summary dataframe for all synchronous backends.
- Fix the bug in using set, alias attributes in conditions.

Documentation
-------------
- Re-run notebooks to reflect the changes in solve summary.

Testing
-------
- Add tests for the returned summary dataframe from solve.
- Add tests for solve with trace options.


GAMSPy 0.11.1
=============

General
-------
- Fix missing atttributes of Alias such as .first, .last etc.
- Fix global option bug
- Display summary on Jupyter Notebook.

Testing
-------
- Add tests for Alias attributes.

GAMSPy 0.11.0
=============

General
-------
- Generate expression representation as soon as it is created to avoid tall recursions.
- Find variables in equations by iteratively traversing instead of doing recursion.
- Add NEOS Server as a backend to solve models.
- Fix domain for the equations that were specified in the constructor of the equation.
- Check if the container of domain symbols of a symbol match with the symbol's container.
- Check if the container is valid before running the model.

Documentation
-------------
- Add documentation for NEOS backend.

Testing
-------
- Add NEOS Server as a backend to solve models.
- Add tests for NEOS backend.
- Add tests for equations that were defined in the constructor.
- Add tests for checking the containers of domain symbols.

GAMSPy 0.10.5
=============

General
-------
- Fix the issue of not setting options that are set to 0 (bug fix)

Testing
-------
- Remove duplicated equations in models for MCP models.

GAMSPy 0.10.4
=============

General
-------
- Fix not equals overload of Ord and Card operations (bug fix)
- Refactor generation of GAMS string

Documentation
-------------
- Move doc dependencies to pyproject.toml

GAMSPy 0.10.3
=============

General
-------
- Allow creating log file in working directory.
- Forbid extra arguments for pydantic models (Options, EngineCofig)

Documentation
-------------
- Update model options table
- Update jupyter notebook examples

Testing
-------
- Adapt tests to new Options class instead of using dictionary.

GAMSPy 0.10.2
=============

General
-------
- Write and read only dirty symbols instead of all symbols to improve performance (~30% improvement on running all model library models).
- Make gdx file names thread safe by using uuid.

Documentation
-------------
- Fix api reference for inherited members.
- Make execution modes and debugging section of container documentation a separate page.

Testing
-------
- Add a new test for sending extra files to GAMS Engine.
- Add scripts/atomic_conda_env.py to avoid race condition for parallel builds in the pipeline.

GAMSPy 0.10.1
=============

General
-------
- Fix ellipsis syntax bug for variable and equation attributes
- Introduce Pydantic as a dependency for options and engine config validation

Documentation
-------------
- Change reference API structure so that each class has its own page

Testing
-------
- Simplify reinstall.py script
- Add tests for options
- Update tests for symbol creation

GAMSPy 0.10.0
=============

- Initial release.
