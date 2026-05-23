"""AST-based Python code scanner for docwhisper.

Parses Python source files and extracts metadata about functions,
classes, and methods — including whether each symbol is documented.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass
class CodeSymbol:
    """Metadata for a single Python code symbol.

    Attributes:
        name: The symbol's identifier.
        qualname: Fully qualified name (e.g. ClassName.method_name).
        kind: One of 'function', 'class', or 'method'.
        lineno: 1-based line number where the symbol is defined.
        file: Absolute path to the source file.
        args: List of argument names (excluding 'self'/'cls').
        return_annotation: String representation of the return annotation, or ''.
        docstring: Existing docstring text, or '' if absent.
        is_public: True if the name does not start with '_'.
    """

    name: str
    qualname: str
    kind: str  # 'function' | 'class' | 'method'
    lineno: int
    file: Path
    args: list[str]
    return_annotation: str
    docstring: str
    is_public: bool

    @property
    def has_docstring(self) -> bool:
        """Return True if this symbol has a non-empty docstring."""
        return bool(self.docstring.strip())

    @property
    def signature(self) -> str:
        """Return a human-readable signature string."""
        args_str = ", ".join(self.args)
        ret = f" -> {self.return_annotation}" if self.return_annotation else ""
        return f"{self.qualname}({args_str}){ret}"


def _extract_docstring(node: ast.AST) -> str:
    """Extract the docstring from a function, class, or module node.

    Args:
        node: An AST node that may contain a docstring as its first statement.

    Returns:
        The docstring text, or an empty string if none is found.
    """
    body = getattr(node, "body", [])
    if not body:
        return ""
    first = body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
        value = first.value.value
        if isinstance(value, str):
            return value
    return ""


def _annotation_to_str(annotation: ast.expr | None) -> str:
    """Convert an AST annotation node to a string representation.

    Args:
        annotation: An AST expression node, or None.

    Returns:
        A string representation of the annotation, or '' if None.
    """
    if annotation is None:
        return ""
    try:
        return ast.unparse(annotation)
    except Exception:
        return ""


def _extract_args(args: ast.arguments, is_method: bool) -> list[str]:
    """Extract argument names from a function's argument specification.

    Args:
        args: The ast.arguments node from a function definition.
        is_method: If True, skips the first positional argument (self/cls).

    Returns:
        A list of argument name strings.
    """
    all_args: list[str] = []

    positional = list(args.posonlyargs) + list(args.args)
    if is_method and positional:
        positional = positional[1:]  # strip self / cls

    all_args.extend(a.arg for a in positional)
    if args.vararg:
        all_args.append(f"*{args.vararg.arg}")
    all_args.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg:
        all_args.append(f"**{args.kwarg.arg}")

    return all_args


class _SymbolVisitor(ast.NodeVisitor):
    """AST visitor that collects CodeSymbol entries from a module."""

    def __init__(self, file: Path) -> None:
        self._file = file
        self._class_stack: list[str] = []
        self.symbols: list[CodeSymbol] = []

    def _in_class(self) -> bool:
        return bool(self._class_stack)

    def _current_class(self) -> str:
        return self._class_stack[-1] if self._class_stack else ""

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        qualname = (
            f"{self._current_class()}.{node.name}" if self._in_class() else node.name
        )
        docstring = _extract_docstring(node)
        self.symbols.append(
            CodeSymbol(
                name=node.name,
                qualname=qualname,
                kind="class",
                lineno=node.lineno,
                file=self._file,
                args=[],
                return_annotation="",
                docstring=docstring,
                is_public=not node.name.startswith("_"),
            )
        )
        self._class_stack.append(node.name)
        self.generic_visit(node)
        self._class_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        in_class = self._in_class()
        qualname = (
            f"{self._current_class()}.{node.name}" if in_class else node.name
        )
        kind = "method" if in_class else "function"
        docstring = _extract_docstring(node)
        args = _extract_args(node.args, is_method=in_class)
        return_annotation = _annotation_to_str(node.returns)

        self.symbols.append(
            CodeSymbol(
                name=node.name,
                qualname=qualname,
                kind=kind,
                lineno=node.lineno,
                file=self._file,
                args=args,
                return_annotation=return_annotation,
                docstring=docstring,
                is_public=not node.name.startswith("_"),
            )
        )
        # Don't recurse into nested functions to keep results clean
        # (nested functions are found but class context resets)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)


def scan_file(path: Path) -> list[CodeSymbol]:
    """Parse a single Python source file and return its code symbols.

    Args:
        path: Path to a Python (.py) source file.

    Returns:
        A list of CodeSymbol objects for every function, class, and method
        found in the file.

    Raises:
        SyntaxError: If the file contains invalid Python syntax.
        OSError: If the file cannot be read.
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    visitor = _SymbolVisitor(path.resolve())
    visitor.visit(tree)
    return visitor.symbols


def scan_path(root: Path) -> Iterator[tuple[Path, list[CodeSymbol]]]:
    """Recursively scan a file or directory for Python code symbols.

    Args:
        root: A Python file or a directory to scan recursively.

    Yields:
        Tuples of (file_path, symbols) for each Python file found.
        Files that fail to parse are silently skipped.
    """
    if root.is_file():
        if root.suffix == ".py":
            try:
                yield root, scan_file(root)
            except (SyntaxError, OSError):
                pass
        return

    for dirpath, dirnames, filenames in os.walk(root):
        # Skip hidden dirs and common non-source dirs
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d not in {"__pycache__", "node_modules", ".git"}
        ]
        for filename in sorted(filenames):
            if filename.endswith(".py"):
                file_path = Path(dirpath) / filename
                try:
                    yield file_path, scan_file(file_path)
                except (SyntaxError, OSError):
                    pass


def count_undocumented(symbols: list[CodeSymbol], public_only: bool = True) -> int:
    """Count symbols that lack docstrings.

    Args:
        symbols: List of CodeSymbol objects to check.
        public_only: If True, only count public symbols (default True).

    Returns:
        The number of symbols without docstrings.
    """
    return sum(
        1
        for s in symbols
        if not s.has_docstring and (not public_only or s.is_public)
    )
