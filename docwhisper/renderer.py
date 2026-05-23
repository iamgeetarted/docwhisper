"""Markdown API reference renderer for docwhisper.

Generates structured, linkable Markdown documentation from a collection
of code symbols, optionally including AI-generated module summaries.
"""

from __future__ import annotations

import textwrap
from collections import defaultdict
from pathlib import Path
from typing import TextIO

from .scanner import CodeSymbol


def _anchor(text: str) -> str:
    """Convert a heading string to a GitHub-compatible anchor fragment.

    Args:
        text: The heading text to convert.

    Returns:
        A lowercase, hyphenated anchor string.
    """
    return text.lower().replace(" ", "-").replace(".", "").replace("/", "-")


def _format_docstring(docstring: str, indent: int = 0) -> str:
    """Format and indent a docstring for Markdown output.

    Args:
        docstring: The raw docstring text.
        indent: Number of spaces to indent each line.

    Returns:
        A formatted, indented string, or a placeholder if the docstring
        is empty.
    """
    if not docstring.strip():
        return " " * indent + "_No description available._"
    cleaned = textwrap.dedent(docstring).strip()
    prefix = " " * indent
    return "\n".join(prefix + line for line in cleaned.splitlines())


def _signature_md(symbol: CodeSymbol) -> str:
    """Format a symbol signature as a Markdown code span.

    Args:
        symbol: The code symbol to format.

    Returns:
        A Markdown fenced code block containing the signature.
    """
    if symbol.return_annotation:
        sig = f"{symbol.qualname}({', '.join(symbol.args)}) -> {symbol.return_annotation}"
    else:
        sig = f"{symbol.qualname}({', '.join(symbol.args)})"
    return f"```python\n{sig}\n```"


def render_symbol(symbol: CodeSymbol) -> str:
    """Render a single symbol as a Markdown section.

    Args:
        symbol: The code symbol to render.

    Returns:
        A Markdown string with a heading, signature, and docstring.
    """
    lines: list[str] = []

    # Heading level depends on kind
    level = "####" if symbol.kind == "method" else "###"
    badge = f"`{symbol.kind}`"
    lines.append(f"{level} `{symbol.qualname}` {badge}")
    lines.append("")
    lines.append(_signature_md(symbol))
    lines.append("")
    lines.append(_format_docstring(symbol.docstring))
    lines.append("")

    return "\n".join(lines)


def render_file_section(
    file_path: Path,
    symbols: list[CodeSymbol],
    module_summary: str = "",
    public_only: bool = True,
) -> str:
    """Render an entire Python file as a Markdown section.

    Groups symbols by class so methods appear under their parent class.

    Args:
        file_path: The path to the source file.
        symbols: All symbols extracted from the file.
        module_summary: Optional module-level description to include.
        public_only: If True, skip symbols with names starting with '_'.

    Returns:
        A Markdown string representing the file's API reference section.
    """
    if public_only:
        symbols = [s for s in symbols if s.is_public]

    if not symbols:
        return ""

    lines: list[str] = []
    rel = file_path.name
    lines.append(f"## `{rel}`")
    lines.append("")

    if module_summary:
        lines.append(module_summary.strip())
        lines.append("")

    # Separate classes from top-level functions
    classes: dict[str, list[CodeSymbol]] = defaultdict(list)
    top_level: list[CodeSymbol] = []

    for sym in symbols:
        if sym.kind == "class":
            classes[sym.name]  # ensure key exists
        elif sym.kind == "method":
            # Find parent class name from qualname
            parent = sym.qualname.rsplit(".", 1)[0] if "." in sym.qualname else ""
            if parent:
                classes[parent].append(sym)
            else:
                top_level.append(sym)
        else:
            top_level.append(sym)

    # Render top-level classes first
    rendered_classes: set[str] = set()
    for sym in symbols:
        if sym.kind == "class" and sym.name not in rendered_classes:
            rendered_classes.add(sym.name)
            lines.append(f"### `{sym.name}` `class`")
            lines.append("")
            lines.append(_signature_md(sym))
            lines.append("")
            lines.append(_format_docstring(sym.docstring))
            lines.append("")
            # Render methods
            for method in classes.get(sym.name, []):
                if method.is_public or not public_only:
                    lines.append(render_symbol(method))

    # Render top-level functions
    if top_level:
        lines.append("### Functions")
        lines.append("")
        for sym in top_level:
            lines.append(render_symbol(sym))

    return "\n".join(lines)


def render_full_docs(
    file_symbols: list[tuple[Path, list[CodeSymbol], str]],
    project_name: str = "API Reference",
    public_only: bool = True,
) -> str:
    """Render complete Markdown API documentation for an entire project.

    Args:
        file_symbols: A list of (file_path, symbols, module_summary) tuples.
            module_summary may be an empty string if not generated.
        project_name: The title to use for the top-level heading.
        public_only: If True, skip private symbols.

    Returns:
        A complete Markdown document as a single string.
    """
    lines: list[str] = [
        f"# {project_name}",
        "",
        "_Generated by [docwhisper](https://github.com/iamgeetarted/docwhisper)_",
        "",
        "## Table of Contents",
        "",
    ]

    # TOC
    toc_entries: list[tuple[str, str]] = []
    for file_path, symbols, _ in file_symbols:
        visible = [s for s in symbols if s.is_public or not public_only]
        if visible:
            label = file_path.name
            toc_entries.append((label, _anchor(f"`{label}`")))

    for label, anchor in toc_entries:
        lines.append(f"- [`{label}`](#{anchor})")

    lines.append("")
    lines.append("---")
    lines.append("")

    # Body
    for file_path, symbols, module_summary in file_symbols:
        section = render_file_section(
            file_path, symbols, module_summary=module_summary, public_only=public_only
        )
        if section:
            lines.append(section)
            lines.append("")
            lines.append("---")
            lines.append("")

    return "\n".join(lines)


def write_docs(
    content: str,
    output: TextIO | None = None,
    output_path: Path | None = None,
) -> None:
    """Write rendered Markdown documentation to a file or stdout.

    Args:
        content: The Markdown string to write.
        output: A writable file-like object. If provided, output_path is ignored.
        output_path: Path to write the file to. Creates parent directories.

    Raises:
        OSError: If the output file cannot be written.
    """
    if output is not None:
        output.write(content)
    elif output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")
    else:
        import sys
        sys.stdout.write(content)
