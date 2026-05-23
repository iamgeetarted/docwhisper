# docwhisper

> AI-powered documentation generator for Python codebases — scan, generate, search, and publish beautiful API references in seconds.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## What is docwhisper?

**docwhisper** is a command-line tool that analyzes your Python source code using AST parsing, identifies missing docstrings, generates them with Claude AI (streaming token-by-token), and produces publication-ready Markdown API references — all from one fast CLI.

Key features:

- **AST-based scanner** — zero runtime imports; inspects your code statically
- **AI docstring generation** — streams from Claude claude-haiku via the Anthropic SDK, respecting your concurrency limits
- **TF-IDF semantic search** — pure NumPy cosine similarity; no scikit-learn required
- **Markdown API reference renderer** — grouped by file and class, with a Table of Contents
- **Rich Live UI** — real-time per-file progress tables and animated spinners
- **Multiple output formats** — `table`, `json`, `markdown` for every command

---

## Installation

```bash
pip install docwhisper
```

Or install from source:

```bash
git clone https://github.com/iamgeetarted/docwhisper.git
cd docwhisper
pip install -e ".[dev]"
```

**Requirements:** Python 3.11+, an `ANTHROPIC_API_KEY` environment variable (for AI features).

---

## Quick Start

```bash
export ANTHROPIC_API_KEY="sk-ant-..."

# Scan a project for undocumented symbols
docwhisper scan ./myproject

# Generate missing docstrings with Claude AI (streams live)
docwhisper generate ./myproject

# Build a full Markdown API reference
docwhisper docs ./myproject --output API.md

# Semantic search across all symbols
docwhisper search "parse HTML content" ./myproject
```

---

## Commands

### `docwhisper scan PATH`

Walks `PATH` recursively, parses every `.py` file with the AST, and displays a Rich table of all symbols — showing type, whether they have a docstring, and argument list.

```
Options:
  --public-only          Only show public symbols (default: all)
  --format table|json|markdown
                         Output format (default: table)
  --verbose              Show timing and extra stats
```

Example output:

```
╭────────────────────────────────────────────╮
│          docwhisper scan results            │
├──────────┬────────────────┬────────┬───────┤
│ File     │ Symbol         │ Type   │ Docs  │
├──────────┼────────────────┼────────┼───────┤
│ utils.py │ parse_config   │ func   │  ✓    │
│ utils.py │ _load_defaults │ func   │  ✗    │
╰──────────┴────────────────┴────────┴───────╯
```

---

### `docwhisper generate PATH`

Generates Google-style docstrings for every undocumented public symbol using Claude claude-haiku. Processing is fully async — up to 4 files run concurrently with a live-updating progress table.

```
Options:
  --no-ai                Skip AI generation (dry run)
  --verbose              Show per-symbol timing
```

The command:
1. Scans `PATH` for missing docstrings
2. Streams each docstring token-by-token from the Anthropic API
3. Injects the docstring directly into the source file
4. Prints a summary with coverage percentage

---

### `docwhisper docs PATH`

Generates a complete, structured Markdown API reference for your project. Symbols are grouped by file and then by class; methods appear nested under their parent class.

```
Options:
  --output FILE          Write output to FILE (default: stdout)
  --no-ai                Skip module-level AI summaries
  --public-only          Only document public symbols
  --project-name NAME    Top-level heading (default: "API Reference")
  --verbose              Show per-file timing
```

The generated document includes:

- Top-level `# Project Name` heading
- Auto-generated Table of Contents with GitHub-compatible anchor links
- Per-file sections with optional AI-generated module summaries
- Per-class and per-function sections with fenced-code signatures

---

### `docwhisper search QUERY PATH`

Performs semantic search across all code symbols using TF-IDF cosine similarity. No ML framework required — everything runs with NumPy.

```
Options:
  --top-k N              Number of results to return (default: 5)
  --threshold FLOAT      Minimum similarity score 0–1 (default: 0.3)
  --format table|json|markdown
```

The search tokenizes both the query and symbol names/docstrings (including camelCase splitting), builds an IDF-weighted matrix, L2-normalizes it, and returns top-k results by cosine similarity.

---

## Architecture

```
docwhisper/
├── scanner.py      — AST walker; extracts CodeSymbol dataclasses
├── generator.py    — Anthropic SDK streaming; builds prompts
├── embedder.py     — Pure-NumPy TF-IDF index + cosine search
├── renderer.py     — Markdown API reference generator
├── display.py      — Rich Live UI: tables, progress, panels
└── cli.py          — argparse entry point; asyncio.TaskGroup orchestration
```

### Concurrency Model

`docwhisper generate` uses `asyncio.TaskGroup` with `asyncio.Semaphore(4)` to process up to 4 files concurrently. Each file's synchronous Anthropic streaming call runs in a `ThreadPoolExecutor` via `loop.run_in_executor`, keeping the event loop unblocked.

### TF-IDF Search

The embedder uses sklearn-style smooth IDF:

```
IDF(t) = log((1 + N) / (1 + df(t))) + 1
```

Rows are L2-normalized so that cosine similarity reduces to a dot product — no separate normalization step needed at query time.

---

## Configuration

| Environment Variable | Description                      | Required |
|----------------------|----------------------------------|----------|
| `ANTHROPIC_API_KEY`  | Your Anthropic API key           | For AI   |

All AI features degrade gracefully when the key is absent — `--no-ai` mode scans and renders without any network calls.

---

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run against a real project
docwhisper scan ./docwhisper --format markdown
```

### Running Tests

The test suite covers the three core modules with real logic (no mocks):

| Module | Tests |
|--------|-------|
| `test_scanner.py` | AST parsing, docstring detection, arg extraction, qualnames |
| `test_embedder.py` | TF-IDF ordering, cosine similarity, threshold filtering |
| `test_renderer.py` | Markdown headings, class grouping, TOC generation |

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

_Built with [Claude](https://www.anthropic.com) and [Rich](https://github.com/Textualize/rich)._
