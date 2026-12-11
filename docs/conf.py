# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
from __future__ import annotations

import gamspy
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.abspath("../src"))
# Local extensions
sys.path.insert(0, os.path.abspath("_ext"))


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "GAMSPy"
copyright = f"{datetime.now().year}, GAMS Development Corporation"
author = "GAMS"
version = gamspy.__version__
language = "en"
html_last_updated_fmt = ""  # to reveal the build date in the pages meta

# -- Switcher ----------------------------------------------------------------
# Define the json_url for our version switcher.
json_url = "https://gamspy.readthedocs.io/en/latest/_static/switcher.json"

is_readthedocs = os.environ.get("READTHEDOCS_VERSION", "dev")
if is_readthedocs == "dev":
    json_url = "_static/switcher.json"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.duration",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.todo",
    "sphinx.ext.viewcode",
    "sphinx.ext.coverage",
    "sphinx.ext.graphviz",
    "sphinx.ext.ifconfig",
    "sphinx_design",
    "sphinx_copybutton",
    "nbsphinx",
    # napoleon must be loaded before numpydoc: run after it, napoleon strips the
    # indentation of the comment numpydoc appends to every docstring.
    "sphinx.ext.napoleon",
    "numpydoc",
    "matplotlib.sphinxext.plot_directive",
    "IPython.sphinxext.ipython_console_highlighting",
    "IPython.sphinxext.ipython_directive",
    "sphinx_favicon",
    "sphinxext.opengraph",
    "llms_txt",
]

# numpydoc renders the NumPy-style docstrings; napoleon only the few Google-style
# sections (Note:, Returns:, ...) that some docstrings still use.
napoleon_numpy_docstring = False
numpydoc_class_members_toctree = False
# These are StrEnums: listing inherited members would pull in str methods
# (count, find, ...) whose signatures autodoc cannot format.
numpydoc_show_inherited_class_members = {
    "gamspy.FileFormat": False,
    "gamspy.EquationType": False,
}
copybutton_prompt_text = ">>> "

# The solver list in the FAQ comes from GAMSPy itself so that it cannot go stale.
_available_solvers = gamspy.utils.getAvailableSolvers()
rst_epilog = f"""
.. |num_available_solvers| replace:: {len(_available_solvers)}
.. |available_solvers| replace:: {", ".join(_available_solvers)}
"""

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    # Copies for the "Open in Colab" badges, which load them from GitHub.
    "user/notebooks/*_colab.ipynb",
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False

# Canonical URL — Read the Docs injects READTHEDOCS_CANONICAL_URL (e.g.
# https://gamspy.readthedocs.io/en/latest/). Setting html_baseurl makes Sphinx
# emit <link rel="canonical"> tags so search engines deduplicate the versioned
# copies of each page. Empty in local builds.
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_theme_options = {
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/GAMS-dev/gamspy",
            "icon": "fa-brands fa-square-github",
            "type": "fontawesome",
        },
        {
            "name": "GAMS",
            "url": "https://www.gams.com",
            "icon": "_static/gams.svg",
            "type": "local",
            "attributes": {"target": "_blank"},
        },
    ],
    "logo": {
        "image_light": "_static/gamspy_logo.png",
        "image_dark": "_static/gamspy_logo_dark.png",
    },
    "switcher": {
        "json_url": json_url,
        "version_match": f"v{version}",
    },
    "navbar_center": ["version-switcher", "navbar-nav"],
    "show_nav_level": 2,
    "show_toc_level": 2,
    "pygments_light_style": "tango",
    "pygments_dark_style": "lightbulb",
}

autodoc_member_order = "groupwise"

# Display todos by setting to True
todo_include_todos = False

favicons = ["gams.ico"]
linkcheck_ignore = [r'https://license.gams.com']

# -- Open Graph / Twitter cards (sphinxext-opengraph) ------------------------
ogp_site_url = html_baseurl or "https://gamspy.readthedocs.io/en/latest/"
ogp_site_name = "GAMSPy Documentation"
ogp_image = "https://gamspy.readthedocs.io/en/latest/_static/gamspy_logo.png"
ogp_type = "website"
# Auto-generate <meta name="description"> from each page's first paragraph for
# pages without an explicit ".. meta::" directive.
ogp_enable_meta_description = True
ogp_description_length = 200

# -- Sitemap (sphinx-sitemap) ------------------------------------------------
# READTHEDOCS_CANONICAL_URL already carries the language/version path, so emit
# bare page links to avoid duplicating it.
sitemap_url_scheme = "{link}"
# The sitemap needs the base URL, which only Read the Docs provides.
if html_baseurl:
    extensions.append("sphinx_sitemap")

# -- llms.txt (docs/_ext/llms_txt.py) -----------------------------------------
llms_txt_base_url = ogp_site_url
llms_txt_summary = (
    "GAMSPy is a fast algebraic modeling and mathematical optimization package in Python."
    " It is an algebraic modeling interface that turns Python objects (Container, Set, Parameter,"
    " Variable, Equation, Model) into GAMS code and solves the models with GAMS"
    " and its solvers."
)
llms_txt_details = f"""- Install with `pip install gamspy`, import with `import gamspy as gp`.
- This is the documentation of GAMSPy {version}.
- Condition an equation's domain on the left-hand side:
  `eq[i].where[cond] = lhs <= rhs`.
- Condition an operation over several indices with
  `gp.Sum(gp.Domain(i, j).where[cond], expr)`; a tuple such as `(i, j)` has no `where`.
- The text of the guides and the CLI reference is in
  [llms-full.txt]({llms_txt_base_url}llms-full.txt). For the API, read the
  docstrings of the installed `gamspy` package. If you do not have access to 
  the package, fetch specific API pages from the online reference listed in 
  https://gamspy.readthedocs.io/en/latest/reference/index.html
"""
llms_txt_optional = ["Release Notes"]
llms_txt_full_exclude = ["API Reference"]


def _unscope_builtin_refs(app, doctree):
    """Resolve references to builtins such as ``type`` by exact name only.

    Sphinx searches annotation references in signatures (``type[_SymbolT]``)
    fuzzily, so ``type`` would match both ``Equation.type`` and
    ``Variable.type``, warn, and link to the wrong one.
    """
    import builtins

    from sphinx.addnodes import pending_xref

    for node in doctree.findall(pending_xref):
        if (
            node.get("refdomain") == "py"
            and node.get("reftype") == "class"
            and node.get("reftarget") in vars(builtins)
            and node.hasattr("refspecific")
            and not node["refspecific"]
        ):
            del node["refspecific"]


def setup(app):
    app.connect("doctree-read", _unscope_builtin_refs)
    # Analytics
    app.add_js_file(
        "https://plausible.io/js/plausible.js",
        async_="async",
        defer="defer",
        data_domain="gamspy.readthedocs.io"
    )
