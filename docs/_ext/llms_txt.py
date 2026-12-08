"""
Write llms.txt and llms-full.txt at the root of the HTML output.

llms.txt lists the pages in the order of the toctree, one section per entry
of the root toctree, with each page's meta description. llms-full.txt holds
the text of the pages, rendered from the resolved doctrees so that notebooks and
autodoc directives come out as text rather than as their source.
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING, Any

from docutils import nodes
from sphinx import addnodes
from sphinx.util import logging
from sphinx.writers.text import TextTranslator

if TYPE_CHECKING:
    from sphinx.application import Sphinx
    from sphinx.builders import Builder

logger = logging.getLogger(__name__)

_DESCRIPTION_LENGTH = 200
# Shorter meta descriptions, such as "GAMSPy User Guide", say no more than the
# title, and shorter paragraphs are author lines and the like.
_MIN_DESCRIPTION_WORDS = 4
# A paragraph in these is a list item, a parameter description, ... rather than
# a summary of the page.
_NOT_SUMMARY = (nodes.list_item, nodes.field_list, nodes.definition_list, nodes.table)
_PAGE_SEPARATOR = "=" * 80


class _LlmsTextTranslator(TextTranslator):
    """Plain text translator that tolerates nodes without a text visitor."""

    def __init__(self, document: nodes.document, builder: Builder) -> None:
        super().__init__(document, builder)  # ty: ignore[invalid-argument-type]
        # The HTML builder keeps no section numbers for the text writer.
        self.add_secnumbers = False

    def unknown_visit(self, node: nodes.Node) -> None:
        # Nodes of extensions that only render to HTML (sphinx-design cards,
        # nbsphinx prompts, ...): keep their children.
        pass

    def unknown_departure(self, node: nodes.Node) -> None:
        pass

    def visit_image(self, node: nodes.Element) -> None:
        if node.get("alt"):
            self.add_text(f"[image: {node['alt']}]")

        raise nodes.SkipNode

    def visit_compound(self, node: nodes.Element) -> None:
        # The page list a toctree expands to: the pages follow anyway.
        if "toctree-wrapper" in node["classes"]:
            raise nodes.SkipNode

        super().visit_compound(node)

    def visit_inline(self, node: nodes.Element) -> None:
        # The "[source]" link of sphinx.ext.viewcode.
        if "viewcode-link" in node["classes"]:
            raise nodes.SkipNode

        super().visit_inline(node)


def _toctree_order(app: Sphinx) -> list[tuple[str, int]]:
    """Every document reachable from the root toctree, with its depth."""
    includes = app.env.toctree_includes
    order: list[tuple[str, int]] = []
    seen: set[str] = set()

    def visit(docname: str, depth: int) -> None:
        for child in includes.get(docname, []):
            if child in seen or child not in app.env.all_docs:
                continue
            seen.add(child)
            order.append((child, depth))
            visit(child, depth + 1)

    seen.add(app.config.root_doc)
    visit(app.config.root_doc, 0)
    return order


def _root_toctree_titles(app: Sphinx) -> dict[str, str]:
    """Explicit titles of the root toctree entries, such as "CLI Reference"."""
    titles = {}
    for toctree in app.env.get_doctree(app.config.root_doc).findall(addnodes.toctree):
        for title, docname in toctree["entries"]:
            if title:
                titles[docname] = title

    return titles


def _count_ancestors(node: nodes.Node, types: tuple[type[nodes.Node], ...]) -> int:
    count = 0
    parent = node.parent
    while parent is not None:
        count += isinstance(parent, types)
        parent = parent.parent

    return count


def _description(doctree: nodes.document) -> str:
    for node in doctree.findall(nodes.meta):
        text = " ".join(node.get("content", "").split())
        if node.get("name") == "description" and (
            len(text.split()) >= _MIN_DESCRIPTION_WORDS
        ):
            return text

    # Otherwise the first paragraph, which is the docstring summary on the API
    # reference pages. Skip expanded toctrees, badges and "Bases: object", and
    # docstrings that describe only part of the page: those of methods, or of
    # one of several functions.
    objects = [
        desc
        for desc in doctree.findall(addnodes.desc)
        if not _count_ancestors(desc, (addnodes.desc,))
    ]
    max_desc_depth = 1 if len(objects) == 1 else 0
    for paragraph in doctree.findall(nodes.paragraph):
        text = " ".join(paragraph.astext().split())
        if (
            isinstance(paragraph, addnodes.compact_paragraph)
            or _count_ancestors(paragraph, _NOT_SUMMARY)
            or _count_ancestors(paragraph, (addnodes.desc,)) > max_desc_depth
            or any(paragraph.findall(nodes.image))
            or text.startswith("Bases:")
            or len(text.split()) < _MIN_DESCRIPTION_WORDS
        ):
            continue

        if len(text) > _DESCRIPTION_LENGTH:
            text = text[: _DESCRIPTION_LENGTH - 3].rsplit(" ", 1)[0] + "..."
        return text

    return ""


def _render_text(app: Sphinx, doctree: nodes.document) -> str:
    translator = _LlmsTextTranslator(doctree, app.builder)
    # Handlers that extensions registered for the text builder, as
    # SphinxComponentRegistry.create_translator would attach them.
    for name, (visit, depart) in app.registry.translation_handlers.get(
        "text", {}
    ).items():
        setattr(translator, f"visit_{name}", MethodType(visit, translator))
        if depart:
            setattr(translator, f"depart_{name}", MethodType(depart, translator))

    doctree.walkabout(translator)
    return translator.body.strip()


def _write_files(app: Sphinx, exception: Exception | None) -> None:
    if exception is not None or app.builder.format != "html":
        return

    config = app.config
    base_url = config.llms_txt_base_url or config.html_baseurl or ""
    if base_url and not base_url.endswith("/"):
        base_url += "/"

    header = [f"# {config.project}", ""]
    if config.llms_txt_summary:
        header += [f"> {' '.join(config.llms_txt_summary.split())}", ""]

    index = [*header]
    if config.llms_txt_details:
        index += [config.llms_txt_details.strip(), ""]
    full = [*header]
    section_titles = _root_toctree_titles(app)
    optional = excluded = False
    for docname, depth in _toctree_order(app):
        doctree = app.env.get_and_resolve_doctree(docname, app.builder)
        title = app.env.titles[docname].astext()
        url = base_url + app.builder.get_target_uri(docname)

        if depth == 0:
            # One section per entry of the root toctree.
            section = section_titles.get(docname, title)
            optional = section in config.llms_txt_optional
            excluded = section in config.llms_txt_full_exclude
            index += ["", f"## {'Optional' if optional else section}", ""]

        if optional:
            # Only the first page of an optional section, not its subpages.
            if depth == 0:
                index.append(f"- [{section}]({url})")
            continue

        entry = f"{'  ' * max(depth - 1, 0)}- [{title}]({url})"
        description = _description(doctree)
        if description:
            entry += f": {description}"
        index.append(entry)

        if excluded:
            continue

        full += [_PAGE_SEPARATOR, f"Source: {url}", _PAGE_SEPARATOR, ""]
        full += [_render_text(app, doctree), ""]

    outdir = Path(app.outdir)
    (outdir / "llms.txt").write_text("\n".join(index) + "\n", encoding="utf-8")
    (outdir / "llms-full.txt").write_text("\n".join(full) + "\n", encoding="utf-8")
    logger.info("llms_txt: wrote llms.txt and llms-full.txt")


def setup(app: Sphinx) -> dict[str, Any]:
    # Absolute URL the links start with. Falls back to html_baseurl.
    app.add_config_value("llms_txt_base_url", "", "html", str)
    # The blockquote under the title.
    app.add_config_value("llms_txt_summary", "", "html", str)
    # Markdown placed between the summary and the page lists.
    app.add_config_value("llms_txt_details", "", "html", str)
    # Titles of root toctree entries listed under "## Optional" in llms.txt and
    # left out of llms-full.txt.
    app.add_config_value("llms_txt_optional", [], "html", list)
    # Titles of root toctree entries listed in llms.txt but left out of
    # llms-full.txt.
    app.add_config_value("llms_txt_full_exclude", [], "html", list)
    app.connect("build-finished", _write_files)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
