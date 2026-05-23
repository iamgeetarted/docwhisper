"""Rich Live UI components for docwhisper.

Provides Rich tables, panels, and live-updating progress displays
for the scan, generate, and docs commands.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from .scanner import CodeSymbol


# Shared console instance
console = Console()

# Status colors
_STATUS_COLORS: dict[str, str] = {
    "pending": "dim",
    "processing": "yellow",
    "done": "green",
    "error": "red",
}

_KIND_COLORS: dict[str, str] = {
    "function": "cyan",
    "class": "magenta",
    "method": "blue",
}


def make_scan_table(
    results: list[tuple[Path, list[CodeSymbol]]],
    public_only: bool = False,
    format: Literal["table", "json", "markdown"] = "table",
) -> Table | str:
    """Build a Rich table (or JSON/Markdown string) of scan results.

    Args:
        results: List of (file_path, symbols) tuples from the scanner.
        public_only: If True, filter out private symbols.
        format: Output format — 'table' returns a Rich Table, 'json' and
            'markdown' return formatted strings.

    Returns:
        A Rich Table object when format='table', or a plain string for
        'json' and 'markdown' formats.
    """
    if format == "json":
        return _scan_to_json(results, public_only)
    if format == "markdown":
        return _scan_to_markdown(results, public_only)
    return _scan_to_table(results, public_only)


def _scan_to_table(
    results: list[tuple[Path, list[CodeSymbol]]], public_only: bool
) -> Table:
    """Render scan results as a Rich Table.

    Args:
        results: Scan results from the scanner.
        public_only: Whether to show only public symbols.

    Returns:
        A populated Rich Table.
    """
    table = Table(
        title="[bold]docwhisper scan results[/bold]",
        box=box.ROUNDED,
        show_lines=False,
        header_style="bold bright_white",
        expand=False,
    )
    table.add_column("File", style="dim", no_wrap=True)
    table.add_column("Symbol", style="bold")
    table.add_column("Type", justify="center")
    table.add_column("Has Docs", justify="center")
    table.add_column("Args", style="dim")

    for file_path, symbols in results:
        for sym in symbols:
            if public_only and not sym.is_public:
                continue
            has_docs = Text("✓", style="green") if sym.has_docstring else Text("✗", style="red")
            kind_color = _KIND_COLORS.get(sym.kind, "white")
            kind_text = Text(sym.kind, style=kind_color)
            args_str = ", ".join(sym.args[:4])
            if len(sym.args) > 4:
                args_str += f" +{len(sym.args) - 4}"

            table.add_row(
                file_path.name,
                sym.qualname,
                kind_text,
                has_docs,
                args_str,
            )

    return table


def _scan_to_json(
    results: list[tuple[Path, list[CodeSymbol]]], public_only: bool
) -> str:
    """Render scan results as a JSON string.

    Args:
        results: Scan results from the scanner.
        public_only: Whether to include only public symbols.

    Returns:
        A formatted JSON string.
    """
    import json

    output = []
    for file_path, symbols in results:
        for sym in symbols:
            if public_only and not sym.is_public:
                continue
            output.append(
                {
                    "file": str(file_path),
                    "name": sym.qualname,
                    "kind": sym.kind,
                    "has_docstring": sym.has_docstring,
                    "lineno": sym.lineno,
                    "args": sym.args,
                    "return_annotation": sym.return_annotation,
                }
            )
    return json.dumps(output, indent=2)


def _scan_to_markdown(
    results: list[tuple[Path, list[CodeSymbol]]], public_only: bool
) -> str:
    """Render scan results as a Markdown table.

    Args:
        results: Scan results from the scanner.
        public_only: Whether to include only public symbols.

    Returns:
        A Markdown-formatted table string.
    """
    lines = [
        "| File | Symbol | Type | Has Docs | Args |",
        "|------|--------|------|----------|------|",
    ]
    for file_path, symbols in results:
        for sym in symbols:
            if public_only and not sym.is_public:
                continue
            has_docs = "✓" if sym.has_docstring else "✗"
            args_str = ", ".join(sym.args[:4])
            if len(sym.args) > 4:
                args_str += f" +{len(sym.args) - 4}"
            lines.append(
                f"| `{file_path.name}` | `{sym.qualname}` | {sym.kind} | {has_docs} | {args_str} |"
            )
    return "\n".join(lines)


def make_progress_table(
    file_statuses: dict[str, dict],
) -> Table:
    """Build a live-updating progress table for the generate command.

    Args:
        file_statuses: Mapping from file name to a dict with keys:
            - 'status': one of 'pending', 'processing', 'done', 'error'
            - 'generated': int count of docstrings generated so far
            - 'total': int count of symbols needing docstrings

    Returns:
        A Rich Table showing per-file generation progress.
    """
    table = Table(
        title="[bold]docwhisper generate[/bold]",
        box=box.SIMPLE_HEAD,
        header_style="bold bright_white",
        expand=False,
    )
    table.add_column("File", style="dim", no_wrap=True)
    table.add_column("Status", justify="center")
    table.add_column("Progress", justify="right")

    for file_name, info in file_statuses.items():
        status = info.get("status", "pending")
        generated = info.get("generated", 0)
        total = info.get("total", 0)
        color = _STATUS_COLORS.get(status, "white")

        if status == "processing":
            status_text = Text("⟳ processing", style=color)
        elif status == "done":
            status_text = Text("✓ done", style=color)
        elif status == "error":
            status_text = Text("✗ error", style=color)
        else:
            status_text = Text("· pending", style=color)

        progress_str = f"{generated}/{total}" if total > 0 else "–"
        table.add_row(file_name, status_text, progress_str)

    return table


def make_generate_progress() -> Progress:
    """Create a Rich Progress instance for the generate command.

    Returns:
        A configured Progress object with spinner, bar, and timing columns.
    """
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    )


def print_summary(
    total_files: int,
    total_symbols: int,
    documented: int,
    generated: int = 0,
    elapsed: float = 0.0,
    verbose: bool = False,
) -> None:
    """Print a styled summary panel after a command completes.

    Args:
        total_files: Number of Python files processed.
        total_symbols: Total number of public symbols found.
        documented: Number of symbols that have (or now have) docstrings.
        generated: Number of new docstrings generated by AI (default 0).
        elapsed: Wall-clock time in seconds (used when verbose=True).
        verbose: If True, include timing information in the summary.
    """
    coverage = (documented / total_symbols * 100) if total_symbols else 0.0
    lines = [
        f"[bold]Files scanned:[/bold]     {total_files}",
        f"[bold]Symbols found:[/bold]     {total_symbols}",
        f"[bold]Documented:[/bold]        {documented} ([cyan]{coverage:.1f}%[/cyan])",
    ]
    if generated:
        lines.append(f"[bold]AI generated:[/bold]      [green]{generated}[/green]")
    if verbose and elapsed:
        lines.append(f"[bold]Time elapsed:[/bold]      {elapsed:.2f}s")

    panel = Panel(
        "\n".join(lines),
        title="[bold bright_white]Summary[/bold bright_white]",
        border_style="bright_blue",
        expand=False,
    )
    console.print(panel)


def make_live() -> Live:
    """Create a Rich Live context manager for real-time UI updates.

    Returns:
        A Live object configured with the shared console.
    """
    return Live(console=console, refresh_per_second=10)
