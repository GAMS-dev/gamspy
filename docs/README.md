# GAMSPy Documentation

This folder contains the Sphinx source of the GAMSPy documentation
(reStructuredText, numpydoc and nbsphinx).

## Install Dependencies

From the repository root:

```sh
uv sync --group doc
```

Building also needs `make` and `pandoc` on your `PATH`.

## Build

```sh
cd docs
make html
```

The HTML output is written to `docs/_build/html`. Run `make clean` first for a
full rebuild.

## Check

```sh
cd docs
make linkcheck                           # check external links
pytest --nbmake user/notebooks/*.ipynb   # execute the notebooks
```

The API reference pages in `reference/` are written by hand, not generated with
`sphinx-apidoc`.
