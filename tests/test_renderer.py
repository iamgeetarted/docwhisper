"""Tests for the docwhisper Markdown renderer module.

Verifies that symbols are rendered with correct headings, signatures,
and docstrings, and that the full document structure is well-formed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from docwhisper.scanner import CodeSymbol
from docwhisper.renderer import (
    render_symbol,
    render_file_section,
    render_full_docs,
    _anchor,
    _format_docstring,
    _signature_md,
)


def _make_symbol(
    name: str,
    qualname: str | None = None,
    kind: str = "function",
    docstring: str = "",
    args: list[str] | None = None,
    return_annotation: str = "",
    is_public: bool = True,
) -> CodeSymbol:
    """Helper to construct a CodeSymbol for renderer tests."""
    return CodeSymbol(
        name=name,
        qualname=qualname or name,
        kind=kind,
        lineno=1,
        file=Path("module.py"),
        args=args or [],
        return_annotation=return_annotation,
        docstring=docstring,
        is_public=is_public,
    )


# ---------------------------------------------------------------------------
# _anchor
# ---------------------------------------------------------------------------

def test_anchor_lowercases_and_hyphens():
    """`_anchor` converts spaces to hyphens and lowercases the text."""
    assert _anchor("My Module") == "my-module"


def test_anchor_removes_dots():
    """`_anchor` strips dots from the text."""
    assert _anchor("`utils.py`") == "`utilspy`"


# ---------------------------------------------------------------------------
# _format_docstring
# ---------------------------------------------------------------------------

def test_format_docstring_empty_returns_placeholder():
    """An empty docstring produces an italicised placeholder."""
    result = _format_docstring("")
    assert "_No description available._" in result


def test_format_docstring_preserves_content():
    """Non-empty docstrings are returned with content intact."""
    result = _format_docstring("Return the sum of two numbers.")
    assert "Return the sum of two numbers." in result


def test_format_docstring_indents_correctly():
    """Indent parameter adds the right number of leading spaces."""
    result = _format_docstring("Do something.", indent=4)
    assert result.startswith("    ")


# ---------------------------------------------------------------------------
# _signature_md
# ---------------------------------------------------------------------------

def test_signature_md_with_return_annotation():
    """Signature includes the return annotation when present."""
    sym = _make_symbol("greet", args=["name: str"], return_annotation="str")
    result = _signature_md(sym)
    assert "-> str" in result
    assert "greet" in result
    assert "```python" in result


def test_signature_md_without_return_annotation():
    """Signature omits the arrow when there is no return annotation."""
    sym = _make_symbol("do_thing", args=["x"])
    result = _signature_md(sym)
    assert "->" not in result
    assert "do_thing(x)" in result


# ---------------------------------------------------------------------------
# render_symbol
# ---------------------------------------------------------------------------

def test_render_symbol_function_heading():
    """Functions are rendered with a ### heading."""
    sym = _make_symbol("compute_sum", docstring="Add two numbers.", args=["a", "b"])
    result = render_symbol(sym)

    assert "### `compute_sum`" in result
    assert "`function`" in result


def test_render_symbol_method_heading():
    """Methods are rendered with a #### heading."""
    sym = _make_symbol("run", qualname="Runner.run", kind="method", docstring="Run the task.")
    result = render_symbol(sym)

    assert "#### `Runner.run`" in result
    assert "`method`" in result


def test_render_symbol_includes_docstring():
    """The docstring content appears in the rendered output."""
    sym = _make_symbol("fetch", docstring="Fetch data from a remote endpoint.")
    result = render_symbol(sym)

    assert "Fetch data from a remote endpoint." in result


def test_render_symbol_missing_docstring_shows_placeholder():
    """A symbol without a docstring shows the placeholder text."""
    sym = _make_symbol("mystery")
    result = render_symbol(sym)

    assert "_No description available._" in result


# ---------------------------------------------------------------------------
# render_file_section
# ---------------------------------------------------------------------------

def test_render_file_section_contains_filename():
    """The file section heading includes the filename."""
    sym = _make_symbol("do_work", docstring="Do some work.")
    result = render_file_section(Path("worker.py"), [sym])

    assert "## `worker.py`" in result


def test_render_file_section_public_only_filters_private():
    """Private symbols (underscore-prefixed) are excluded when public_only=True."""
    public = _make_symbol("public_func", docstring="Public.", is_public=True)
    private = _make_symbol("_private_func", docstring="Private.", is_public=False)

    result = render_file_section(Path("mod.py"), [public, private], public_only=True)
    assert "public_func" in result
    assert "_private_func" not in result


def test_render_file_section_includes_private_when_flag_off():
    """Private symbols appear when public_only=False."""
    public = _make_symbol("public_func", docstring="Public.", is_public=True)
    private = _make_symbol("_private_func", docstring="Private.", is_public=False)

    result = render_file_section(Path("mod.py"), [public, private], public_only=False)
    assert "_private_func" in result


def test_render_file_section_module_summary_included():
    """Module summary text appears in the file section."""
    sym = _make_symbol("process", docstring="Process things.")
    result = render_file_section(
        Path("proc.py"), [sym], module_summary="Handles all processing tasks."
    )
    assert "Handles all processing tasks." in result


def test_render_file_section_class_groups_methods():
    """Methods are rendered under their parent class heading."""
    cls = _make_symbol("Parser", kind="class", docstring="Parses content.")
    method = _make_symbol(
        "parse",
        qualname="Parser.parse",
        kind="method",
        docstring="Parse raw text.",
        is_public=True,
    )

    result = render_file_section(Path("parser.py"), [cls, method])

    # Class heading appears first
    class_pos = result.find("### `Parser`")
    method_pos = result.find("#### `Parser.parse`")
    assert class_pos != -1
    assert method_pos != -1
    assert class_pos < method_pos


def test_render_file_section_top_level_functions_section():
    """Top-level functions appear under a ### Functions heading."""
    sym1 = _make_symbol("alpha", docstring="Alpha function.")
    sym2 = _make_symbol("beta", docstring="Beta function.")

    result = render_file_section(Path("funcs.py"), [sym1, sym2])
    assert "### Functions" in result


def test_render_file_section_empty_returns_empty_string():
    """A file with no visible symbols returns an empty string."""
    private = _make_symbol("_hidden", is_public=False)
    result = render_file_section(Path("empty.py"), [private], public_only=True)
    assert result == ""


# ---------------------------------------------------------------------------
# render_full_docs
# ---------------------------------------------------------------------------

def test_render_full_docs_has_top_level_heading():
    """The full document starts with the project name heading."""
    sym = _make_symbol("main", docstring="Entry point.")
    result = render_full_docs([(Path("main.py"), [sym], "")], project_name="MyProject")

    assert "# MyProject" in result


def test_render_full_docs_has_table_of_contents():
    """The full document includes a Table of Contents section."""
    sym = _make_symbol("setup", docstring="Setup the environment.")
    result = render_full_docs([(Path("setup.py"), [sym], "")], project_name="Docs")

    assert "## Table of Contents" in result
    assert "setup.py" in result


def test_render_full_docs_has_generated_footer():
    """The full document includes the docwhisper attribution link."""
    sym = _make_symbol("run", docstring="Run the app.")
    result = render_full_docs([(Path("app.py"), [sym], "")])

    assert "docwhisper" in result


def test_render_full_docs_multiple_files():
    """Multiple files each appear as separate sections in the document."""
    sym_a = _make_symbol("func_a", docstring="Function A.")
    sym_b = _make_symbol("func_b", docstring="Function B.")

    result = render_full_docs(
        [
            (Path("module_a.py"), [sym_a], ""),
            (Path("module_b.py"), [sym_b], ""),
        ],
        project_name="Multi",
    )

    assert "## `module_a.py`" in result
    assert "## `module_b.py`" in result


def test_render_full_docs_with_module_summary():
    """Module summaries appear in the correct file section."""
    sym = _make_symbol("compute", docstring="Compute things.")
    result = render_full_docs(
        [(Path("math_utils.py"), [sym], "Provides mathematical utility functions.")],
        project_name="Utils",
    )

    assert "Provides mathematical utility functions." in result
