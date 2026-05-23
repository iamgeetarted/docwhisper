"""Command-line interface for docwhisper.

Provides four commands:
  scan      — show undocumented symbols in a Python file or directory
  generate  — AI-generate missing docstrings with live Rich progress
  docs      — generate a full Markdown API reference
  search    — semantically search documented functions via TF-IDF
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.text import Text

from . import __version__
from .display import (
    console,
    make_live,
    make_progress_table,
    make_scan_table,
    print_summary,
)
from .embedder import TFIDFIndex, build_index, embed_symbols, search
from .generator import generate_docstring, is_ai_available, stream_docstring, stream_module_doc
from .renderer import render_full_docs, write_docs
from .scanner import CodeSymbol, count_undocumented, scan_file, scan_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_ai(no_ai: bool) -> bool:
    """Return True if AI generation should proceed.

    Args:
        no_ai: Whether --no-ai was passed.

    Returns:
        True if AI is available and not suppressed, False otherwise.
    """
    if no_ai:
        return False
    if not is_ai_available():
        console.print(
            "[yellow]Warning:[/yellow] ANTHROPIC_API_KEY not set — running without AI."
        )
        return False
    return True


def _collect_all(path: Path) -> list[tuple[Path, list[CodeSymbol]]]:
    """Collect all (file, symbols) pairs from a path.

    Args:
        path: A Python file or directory to scan.

    Returns:
        A list of (file_path, symbols) tuples.
    """
    return list(scan_path(path))


# ---------------------------------------------------------------------------
# scan command
# ---------------------------------------------------------------------------

def cmd_scan(args: argparse.Namespace) -> int:
    """Execute the scan command.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code (0 = success).
    """
    path = Path(args.path)
    if not path.exists():
        console.print(f"[red]Error:[/red] Path does not exist: {path}")
        return 1

    start = time.monotonic()
    results = _collect_all(path)

    if not results:
        console.print("[yellow]No Python files found.[/yellow]")
        return 0

    # Render
    output = make_scan_table(results, public_only=False, format=args.format)

    if args.format == "table":
        console.print(output)
    else:
        if args.output:
            Path(args.output).write_text(str(output), encoding="utf-8")
            console.print(f"[green]Written to[/green] {args.output}")
        else:
            print(output)

    # Summary
    total_symbols = sum(len(syms) for _, syms in results)
    public_syms = [s for _, syms in results for s in syms if s.is_public]
    documented = sum(1 for s in public_syms if s.has_docstring)
    elapsed = time.monotonic() - start

    if args.format == "table":
        print_summary(
            total_files=len(results),
            total_symbols=len(public_syms),
            documented=documented,
            elapsed=elapsed,
            verbose=args.verbose,
        )

    return 0


# ---------------------------------------------------------------------------
# generate command
# ---------------------------------------------------------------------------

async def _generate_file(
    file_path: Path,
    symbols: list[CodeSymbol],
    statuses: dict[str, dict[str, Any]],
    live: Live,
    verbose: bool,
) -> int:
    """Generate docstrings for all undocumented public symbols in a file.

    Args:
        file_path: Path to the source file being processed.
        symbols: Symbols extracted from the file.
        statuses: Shared dict tracking per-file progress for the Live display.
        live: The Rich Live context for real-time updates.
        verbose: Whether to print per-symbol timing.

    Returns:
        The number of docstrings generated.
    """
    key = file_path.name
    undocumented = [s for s in symbols if s.is_public and not s.has_docstring]

    if not undocumented:
        statuses[key]["status"] = "done"
        statuses[key]["generated"] = 0
        statuses[key]["total"] = 0
        live.update(make_progress_table(statuses))
        return 0

    statuses[key]["status"] = "processing"
    statuses[key]["total"] = len(undocumented)
    statuses[key]["generated"] = 0
    live.update(make_progress_table(statuses))

    generated = 0
    for sym in undocumented:
        sym_start = time.monotonic()
        console.print(f"\n[bold cyan]{sym.qualname}[/bold cyan] ({file_path.name}:{sym.lineno})")

        try:
            chunks: list[str] = []
            for chunk in stream_docstring(sym):
                print(chunk, end="", flush=True)
                chunks.append(chunk)
            print()  # newline after streamed output

            if verbose:
                elapsed = time.monotonic() - sym_start
                console.print(f"  [dim]({elapsed:.2f}s)[/dim]")

            generated += 1
            statuses[key]["generated"] = generated
            live.update(make_progress_table(statuses))

        except Exception as exc:
            console.print(f"[red]Error generating docstring for {sym.qualname}: {exc}[/red]")

    statuses[key]["status"] = "done"
    live.update(make_progress_table(statuses))
    return generated


async def _run_generate(
    results: list[tuple[Path, list[CodeSymbol]]],
    verbose: bool,
    max_concurrent: int = 4,
) -> int:
    """Run generation concurrently across files using asyncio.TaskGroup.

    Args:
        results: List of (file_path, symbols) tuples.
        verbose: Whether to print per-symbol timing.
        max_concurrent: Maximum files to process concurrently.

    Returns:
        Total number of docstrings generated across all files.
    """
    statuses: dict[str, dict[str, Any]] = {
        fp.name: {"status": "pending", "generated": 0, "total": 0}
        for fp, _ in results
    }

    total_generated = 0

    with make_live() as live:
        live.update(make_progress_table(statuses))

        # Process in batches of max_concurrent
        sem = asyncio.Semaphore(max_concurrent)

        async def bounded_generate(
            file_path: Path, symbols: list[CodeSymbol]
        ) -> int:
            async with sem:
                # Run the synchronous generation in a thread to avoid blocking
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(
                    None,
                    _generate_file_sync,
                    file_path,
                    symbols,
                    statuses,
                    live,
                    verbose,
                )

        async with asyncio.TaskGroup() as tg:
            tasks = [
                tg.create_task(bounded_generate(fp, syms))
                for fp, syms in results
            ]

        for task in tasks:
            total_generated += task.result()

    return total_generated


def _generate_file_sync(
    file_path: Path,
    symbols: list[CodeSymbol],
    statuses: dict[str, dict[str, Any]],
    live: Live,
    verbose: bool,
) -> int:
    """Synchronous wrapper around file generation (runs in thread pool).

    Args:
        file_path: Path to the source file.
        symbols: Symbols from the file.
        statuses: Shared progress tracking dict.
        live: The Rich Live instance.
        verbose: Whether to show per-symbol timing.

    Returns:
        Number of docstrings generated.
    """
    key = file_path.name
    undocumented = [s for s in symbols if s.is_public and not s.has_docstring]

    if not undocumented:
        statuses[key]["status"] = "done"
        statuses[key]["generated"] = 0
        statuses[key]["total"] = 0
        live.update(make_progress_table(statuses))
        return 0

    statuses[key]["status"] = "processing"
    statuses[key]["total"] = len(undocumented)
    statuses[key]["generated"] = 0
    live.update(make_progress_table(statuses))

    generated = 0
    for sym in undocumented:
        sym_start = time.monotonic()
        console.print(
            f"\n[bold cyan]{sym.qualname}[/bold cyan] "
            f"[dim]({file_path.name}:{sym.lineno})[/dim]"
        )

        try:
            for chunk in stream_docstring(sym):
                print(chunk, end="", flush=True)
            print()

            if verbose:
                elapsed = time.monotonic() - sym_start
                console.print(f"  [dim]({elapsed:.2f}s)[/dim]")

            generated += 1
            statuses[key]["generated"] = generated
            live.update(make_progress_table(statuses))

        except Exception as exc:
            console.print(f"[red]  Error: {exc}[/red]")
            statuses[key]["status"] = "error"
            live.update(make_progress_table(statuses))

    statuses[key]["status"] = "done"
    live.update(make_progress_table(statuses))
    return generated


def cmd_generate(args: argparse.Namespace) -> int:
    """Execute the generate command.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code (0 = success).
    """
    path = Path(args.path)
    if not path.exists():
        console.print(f"[red]Error:[/red] Path does not exist: {path}")
        return 1

    use_ai = _require_ai(args.no_ai)
    if not use_ai:
        console.print("[yellow]Skipping AI generation (--no-ai or API key missing).[/yellow]")
        return cmd_scan(args)

    start = time.monotonic()
    results = _collect_all(path)
    if not results:
        console.print("[yellow]No Python files found.[/yellow]")
        return 0

    console.print(f"[bold]Scanning[/bold] {path} — found [cyan]{len(results)}[/cyan] files")

    total_generated = asyncio.run(_run_generate(results, verbose=args.verbose))
    elapsed = time.monotonic() - start

    all_symbols = [s for _, syms in results for s in syms if s.is_public]
    documented = sum(1 for s in all_symbols if s.has_docstring) + total_generated

    print_summary(
        total_files=len(results),
        total_symbols=len(all_symbols),
        documented=documented,
        generated=total_generated,
        elapsed=elapsed,
        verbose=args.verbose,
    )
    return 0


# ---------------------------------------------------------------------------
# docs command
# ---------------------------------------------------------------------------

def cmd_docs(args: argparse.Namespace) -> int:
    """Execute the docs command.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code (0 = success).
    """
    path = Path(args.path)
    if not path.exists():
        console.print(f"[red]Error:[/red] Path does not exist: {path}")
        return 1

    use_ai = _require_ai(args.no_ai)
    start = time.monotonic()
    results = _collect_all(path)

    if not results:
        console.print("[yellow]No Python files found.[/yellow]")
        return 0

    console.print(f"[bold]Building docs[/bold] for {len(results)} files…")

    # Build file_symbols with optional module summaries
    file_symbols: list[tuple[Path, list[CodeSymbol], str]] = []
    for file_path, symbols in results:
        module_summary = ""
        if use_ai and symbols:
            try:
                console.print(f"  [dim]Generating module summary for {file_path.name}…[/dim]")
                module_summary = "".join(stream_module_doc(str(file_path), symbols))
            except Exception:
                pass

        # Generate missing docstrings
        if use_ai:
            for sym in symbols:
                if sym.is_public and not sym.has_docstring:
                    try:
                        sym.docstring = generate_docstring(sym)
                    except Exception:
                        pass

        file_symbols.append((file_path, symbols, module_summary))

    project_name = path.name if path.is_dir() else path.stem
    markdown = render_full_docs(
        file_symbols,
        project_name=f"{project_name} API Reference",
    )

    elapsed = time.monotonic() - start

    if args.output:
        out_path = Path(args.output)
        write_docs(markdown, output_path=out_path)
        console.print(f"[green]Docs written to[/green] {out_path}")
    else:
        print(markdown)

    if args.verbose:
        console.print(f"[dim]Generated in {elapsed:.2f}s[/dim]")

    return 0


# ---------------------------------------------------------------------------
# search command
# ---------------------------------------------------------------------------

def cmd_search(args: argparse.Namespace) -> int:
    """Execute the search command.

    Args:
        args: Parsed CLI arguments.

    Returns:
        Exit code (0 = success).
    """
    path = Path(args.path)
    if not path.exists():
        console.print(f"[red]Error:[/red] Path does not exist: {path}")
        return 1

    results = _collect_all(path)
    all_symbols = [s for _, syms in results for s in syms if s.is_public]

    if not all_symbols:
        console.print("[yellow]No public symbols found.[/yellow]")
        return 0

    console.print(f"[dim]Building TF-IDF index over {len(all_symbols)} symbols…[/dim]")
    index = build_index(all_symbols)

    hits = search(
        query=args.query,
        symbols=all_symbols,
        index=index,
        top_k=args.top_k,
        threshold=args.threshold,
    )

    if not hits:
        console.print(
            f"[yellow]No results above threshold {args.threshold:.2f}[/yellow]"
        )
        return 0

    from rich.table import Table
    from rich import box as rbox

    table = Table(
        title=f'[bold]Search: "{args.query}"[/bold]',
        box=rbox.ROUNDED,
        header_style="bold bright_white",
    )
    table.add_column("Score", justify="right", style="cyan", width=7)
    table.add_column("Symbol", style="bold")
    table.add_column("Kind", justify="center")
    table.add_column("File", style="dim")
    table.add_column("Docstring preview", style="italic dim", max_width=60)

    for score, sym in hits:
        preview = sym.docstring.strip().splitlines()[0] if sym.docstring else "–"
        table.add_row(
            f"{score:.3f}",
            sym.qualname,
            sym.kind,
            sym.file.name,
            preview,
        )

    console.print(table)
    return 0


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser.

    Returns:
        A fully configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        prog="docwhisper",
        description="AI-powered Python docstring generator with semantic search.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  docwhisper scan ./myproject\n"
            "  docwhisper generate ./myproject --verbose\n"
            "  docwhisper docs ./myproject --output api.md\n"
            "  docwhisper search 'parse file' ./myproject\n"
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"docwhisper {__version__}"
    )

    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    # --- scan ---
    scan_p = subparsers.add_parser(
        "scan",
        help="Scan a Python file or directory and show what's undocumented.",
    )
    scan_p.add_argument("path", help="Python file or directory to scan.")
    scan_p.add_argument(
        "--format",
        choices=["table", "json", "markdown"],
        default="table",
        help="Output format (default: table).",
    )
    scan_p.add_argument("--output", metavar="FILE", help="Write output to a file.")
    scan_p.add_argument(
        "--verbose", action="store_true", help="Show timing per file."
    )

    # --- generate ---
    gen_p = subparsers.add_parser(
        "generate",
        help="Generate docstrings for undocumented functions (streams AI output live).",
    )
    gen_p.add_argument("path", help="Python file or directory to process.")
    gen_p.add_argument(
        "--no-ai", action="store_true", help="Skip AI generation (offline mode)."
    )
    gen_p.add_argument("--verbose", action="store_true", help="Show timing per file.")

    # --- docs ---
    docs_p = subparsers.add_parser(
        "docs",
        help="Generate a full Markdown API reference for all public symbols.",
    )
    docs_p.add_argument("path", help="Python file or directory to document.")
    docs_p.add_argument(
        "--no-ai",
        action="store_true",
        help="Skip AI generation; use existing docstrings only.",
    )
    docs_p.add_argument(
        "--output", metavar="FILE", help="Write Markdown to a file instead of stdout."
    )
    docs_p.add_argument("--verbose", action="store_true", help="Show timing.")

    # --- search ---
    search_p = subparsers.add_parser(
        "search",
        help="Semantically search documented functions via TF-IDF vectors.",
    )
    search_p.add_argument("query", help="Search query string.")
    search_p.add_argument("path", help="Python file or directory to search.")
    search_p.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        metavar="FLOAT",
        help="Cosine similarity threshold (default: 0.3).",
    )
    search_p.add_argument(
        "--top-k",
        type=int,
        default=5,
        metavar="N",
        help="Maximum number of results (default: 5).",
    )
    search_p.add_argument("--verbose", action="store_true", help="Show index stats.")

    return parser


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

_COMMANDS = {
    "scan": cmd_scan,
    "generate": cmd_generate,
    "docs": cmd_docs,
    "search": cmd_search,
}


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the appropriate command.

    Args:
        argv: Argument list (defaults to sys.argv[1:]).

    Returns:
        Exit code (0 = success, non-zero = error).
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = _COMMANDS.get(args.command)
    if handler is None:
        parser.print_help()
        return 1
    return handler(args)


def entry_point() -> None:
    """Console script entry point registered in pyproject.toml."""
    sys.exit(main())


if __name__ == "__main__":
    entry_point()
