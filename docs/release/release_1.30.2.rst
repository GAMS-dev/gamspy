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

CI/CD changes
-------------
- #988: Attach a CycloneDX SBOM of the runtime dependencies to each GitHub release.


