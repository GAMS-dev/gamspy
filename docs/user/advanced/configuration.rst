.. _setting_gamspy_configurations:

*********************
GAMSPy Configurations
*********************

.. meta::
   :description: Package-wide GAMSPy configuration options, set with gamspy.set_options or GAMSPY_ environment variables.
   :keywords: GAMSPy, gamspy, GAMS, gams, configuration, options, set_options, environment variables, validation

GAMSPy allows setting package wide options via :meth:`gp.set_options <gamspy.set_options>`. For example, 
one can skip the domain validation by setting ``DOMAIN_VALIDATION`` to 0. By default, GAMSPy performs 
domain validation which is helpful while writing mathematical models but might add a small overhead 
to the execution time.

.. code-block:: python

    import gamspy as gp
    gp.set_options({"DOMAIN_VALIDATION": 0})


.. note::
    One can also set the system directory via ``GAMSPY_GAMS_SYSDIR`` option. Beware that if a system directory 
    is given in the constructor of the ``Container``, it overrides this option. Package wide options can also 
    be set via environment variables. Environment variable names are always in the format of ``GAMSPY_<option_name>``.

.. code-block:: bash

    GAMSPY_DOMAIN_VALIDATION=0 python test.py

.. note::
    Note that package wide options are different than :ref:`model options <solve_options>`. While package wide options 
    affect the behavior of the whole package, model options affect the behavior of the solve process.

Available Options
=================

Here is a list of package wide options. Setting an option to a value it does not allow, for example
``VALIDATION`` to 2, raises a ``ValidationError``.

+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| Option Name                  | Type  | Description                                                                                                                              |
+==============================+=======+==========================================================================================================================================+
| VALIDATION                   | int   | Whether to enable all validations of GAMSPy. Set to 1 by default.                                                                        |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| DROP_DOMAIN_VIOLATIONS       | int   | Deprecated. Use the ``drop_domain_violations`` argument of ``setRecords`` or the symbol constructors instead. Set to 0 by default.       |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| DOMAIN_VALIDATION            | int   | Whether to check for domain validation. Set to 1 by default.                                                                             |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| SOLVER_VALIDATION            | int   | Whether to validate the given solver name. Set to 1 by default.                                                                          |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| SOLVER_OPTION_VALIDATION     | int   | Whether to validate solver options. Set to 1 by default.                                                                                 |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| GAMS_SYSDIR                  | str   | Path to the GAMS system directory. Set to gamspy_base directory by default.                                                              |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| LICENSE_PATH                 | str   | Path to the license file. Empty by default, which means that GAMSPy looks for an installed license and falls back to the demo license.   |
|                              |       | A license given in the constructor of the ``Container`` (``Options(license=...)``) overrides this option.                                |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| MAP_SPECIAL_VALUES           | int   | Map special values. Can be disabled for performance if there are no special values in the records. Set to 1 by default.                  |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| ASSUME_VARIABLE_SUFFIX       | int   | Activates or deactivates the automatic addition of .l or .scale attribute to variables on the right-hand side of assignments. Set to 1   |
|                              |       | by default. 0: deactivate, 1: use .l attribute, 2: use .scale attribute.                                                                 |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| USE_PY_VAR_NAME              | str   | "no": Do not try to use the Python variable name as the GAMSPy symbol name.                                                              |
|                              |       | "yes": Try using the variable name as the symbol name. If the variable name is not a valid GAMSPy symbol name, raise ValidationError.    |
|                              |       | "yes-or-autogenerate": Try using the variable name as the symbol name. If the name is not a valid symbol name or if it already exists in |
|                              |       | the container autogenerate a new name. (default value for this option).                                                                  |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| ALLOW_AMBIGUOUS_EQUATIONS    | str   | "auto": Do not allow ambiguous equations in MCP, EMP, MPEC, and RMPEC models but allow them in other model types.                        |
|                              |       | "no": Do not allow ambiguous equations in any model types.                                                                               |
|                              |       | "yes": Allow ambiguous equations in all model types.                                                                                     |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+
| STRICT_POWER_OPERATOR        | int   | Whether ``**`` always maps to GAMS' ``rPower``. Set to 0 by default, which maps an integer exponent to                                   |
|                              |       | ``power`` or ``sqr`` so that a negative base does not become UNDF. 1: always use ``rPower``.                                             |
+------------------------------+-------+------------------------------------------------------------------------------------------------------------------------------------------+

.. warning::
    GAMSPy validations are essential during development. Setting `VALIDATION` to 0 should only be done to improve the performance by skipping the validation steps after you are 
    convinced that your model works as intended. 