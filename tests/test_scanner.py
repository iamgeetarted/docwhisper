"""Tests for the docwhisper scanner module.

Verifies that the AST-based scanner correctly identifies documented
and undocumented symbols in real Python source files.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from docwhisper.scanner import scan_file, count_undocumented, CodeSymbol


@pytest.fixture
def tmp_python_file(tmp_path: Path):
    """Factory fixture that writes a Python source file to a temp directory."""
    def _make(source: str, name: str = "sample.py") -> Path:
        p = tmp_path / name
        p.write_text(textwrap.dedent(source), encoding="utf-8")
        return p
    return _make


def test_scan_file_finds_all_symbols(tmp_python_file):
    """Scanner discovers functions, classes, and methods."""
    source = """\
        def undocumented_func(x, y):
            return x + y

        class MyClass:
            \"\"\"A documented class.\"\"\"

            def documented_method(self):
                \"\"\"Does something.\"\"\"
                pass

            def undocumented_method(self):
                pass

        def documented_func(a: int) -> str:
            \"\"\"Return a string from a.\"\"\"
            return str(a)
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    kinds = {sym.kind for sym in symbols}
    assert "function" in kinds
    assert "class" in kinds
    assert "method" in kinds

    names = {sym.name for sym in symbols}
    assert "undocumented_func" in names
    assert "MyClass" in names
    assert "documented_method" in names
    assert "undocumented_method" in names
    assert "documented_func" in names


def test_scan_file_has_docstring_detection(tmp_python_file):
    """has_docstring is True only for symbols with a docstring."""
    source = """\
        def no_doc(x):
            return x

        def yes_doc(x):
            \"\"\"Returns x unchanged.\"\"\"
            return x
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    by_name = {sym.name: sym for sym in symbols}
    assert not by_name["no_doc"].has_docstring
    assert by_name["yes_doc"].has_docstring


def test_count_undocumented_public_only(tmp_python_file):
    """count_undocumented excludes private (underscore-prefixed) symbols."""
    source = """\
        def public_no_doc(x):
            return x

        def _private_no_doc(x):
            return x

        def public_with_doc(x):
            \"\"\"Has a doc.\"\"\"
            return x
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    # Only public_no_doc should count
    undoc_count = count_undocumented(symbols, public_only=True)
    assert undoc_count == 1


def test_count_undocumented_including_private(tmp_python_file):
    """count_undocumented counts private symbols when public_only=False."""
    source = """\
        def public_no_doc(x):
            return x

        def _private_no_doc(x):
            return x

        def public_with_doc(x):
            \"\"\"Has a doc.\"\"\"
            return x
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    undoc_count = count_undocumented(symbols, public_only=False)
    assert undoc_count == 2


def test_scan_file_is_public_flag(tmp_python_file):
    """is_public is False for names starting with underscore."""
    source = """\
        def _helper():
            pass

        def public_func():
            pass

        class _InternalClass:
            pass
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    by_name = {sym.name: sym for sym in symbols}
    assert not by_name["_helper"].is_public
    assert not by_name["_InternalClass"].is_public
    assert by_name["public_func"].is_public


def test_scan_file_args_extraction(tmp_python_file):
    """Args are extracted correctly, excluding self/cls for methods."""
    source = """\
        class Foo:
            def bar(self, x: int, y: str) -> None:
                pass

        def baz(a, b, c):
            pass
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    by_name = {sym.name: sym for sym in symbols}
    # self should be stripped from method args
    assert "self" not in by_name["bar"].args
    assert "x: int" in by_name["bar"].args or "x" in by_name["bar"].args
    # standalone function keeps all args
    assert len(by_name["baz"].args) == 3


def test_scan_file_return_annotation(tmp_python_file):
    """Return annotations are captured as strings."""
    source = """\
        def greet(name: str) -> str:
            \"\"\"Return a greeting.\"\"\"
            return f"Hello {name}"

        def no_return(x):
            pass
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    by_name = {sym.name: sym for sym in symbols}
    assert by_name["greet"].return_annotation == "str"
    assert by_name["no_return"].return_annotation == ""


def test_scan_file_qualname_for_methods(tmp_python_file):
    """Methods carry a qualified name including the class prefix."""
    source = """\
        class Parser:
            def parse(self, text: str):
                pass
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    methods = [s for s in symbols if s.kind == "method"]
    assert any(sym.qualname == "Parser.parse" for sym in methods)


def test_scan_empty_file(tmp_python_file):
    """Scanning an empty file returns an empty list without error."""
    path = tmp_python_file("")
    symbols = scan_file(path)
    assert symbols == []


def test_scan_async_function(tmp_python_file):
    """Async functions are treated the same as regular functions."""
    source = """\
        async def fetch_data(url: str) -> bytes:
            \"\"\"Fetch data from url.\"\"\"
            ...
    """
    path = tmp_python_file(source)
    symbols = scan_file(path)

    assert len(symbols) == 1
    assert symbols[0].name == "fetch_data"
    assert symbols[0].kind == "function"
    assert symbols[0].has_docstring
