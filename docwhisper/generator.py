"""AI-powered docstring generator using Claude with streaming.

Integrates with the Anthropic API to generate Google-style docstrings
for undocumented Python functions and classes, streamed token-by-token.
"""

from __future__ import annotations

import os
from collections.abc import Generator, Iterator
from typing import TYPE_CHECKING

import anthropic

from .scanner import CodeSymbol

if TYPE_CHECKING:
    pass

_MODEL = "claude-haiku-4-5-20251001"
_MAX_TOKENS = 300


def _build_prompt(symbol: CodeSymbol) -> str:
    """Build the prompt for generating a docstring.

    Args:
        symbol: The code symbol to document.

    Returns:
        A prompt string asking Claude for a concise Google-style docstring.
    """
    kind_label = symbol.kind.capitalize()
    lines = [
        f"Write a concise Google-style docstring for the following Python {symbol.kind}.",
        "",
        f"{kind_label}: {symbol.signature}",
    ]

    if symbol.args:
        lines.append(f"Arguments: {', '.join(symbol.args)}")
    if symbol.return_annotation:
        lines.append(f"Returns: {symbol.return_annotation}")

    lines += [
        "",
        "Rules:",
        "- Output ONLY the docstring body (no triple quotes, no def/class line).",
        "- Start with a one-line summary sentence.",
        "- If there are args, include an Args: section.",
        "- If there is a return annotation, include a Returns: section.",
        "- Keep it concise — 3 to 10 lines total.",
        "- Use imperative mood for the summary (e.g. 'Return the …', 'Load …').",
    ]

    return "\n".join(lines)


def stream_docstring(symbol: CodeSymbol) -> Iterator[str]:
    """Stream a generated docstring for the given symbol, token by token.

    Makes a streaming call to the Anthropic API using claude-haiku and
    yields text chunks as they arrive.

    Args:
        symbol: The code symbol to generate a docstring for.

    Yields:
        Text chunks of the generated docstring as they stream in.

    Raises:
        anthropic.APIError: If the API call fails.
        anthropic.AuthenticationError: If the API key is invalid.
    """
    client = anthropic.Anthropic()
    prompt = _build_prompt(symbol)

    with client.messages.stream(
        model=_MODEL,
        max_tokens=_MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            yield text


def generate_docstring(symbol: CodeSymbol) -> str:
    """Generate a complete docstring for the given symbol (non-streaming).

    Collects all streamed chunks and returns the full docstring body.

    Args:
        symbol: The code symbol to generate a docstring for.

    Returns:
        The complete generated docstring body as a single string.

    Raises:
        anthropic.APIError: If the API call fails.
        anthropic.AuthenticationError: If the API key is invalid.
    """
    return "".join(stream_docstring(symbol))


def stream_module_doc(file_path: str, symbols: list[CodeSymbol]) -> Iterator[str]:
    """Stream a module-level documentation summary for a Python file.

    Analyzes the public symbols in the file and generates a short
    module description suitable for use in a Markdown API reference.

    Args:
        file_path: The path to the Python source file being documented.
        symbols: List of CodeSymbol objects extracted from the file.

    Yields:
        Text chunks of the generated module summary as they stream in.

    Raises:
        anthropic.APIError: If the API call fails.
    """
    public_names = [s.name for s in symbols if s.is_public]
    symbol_list = ", ".join(public_names[:20]) if public_names else "(none)"

    prompt = (
        f"Write a 1-3 sentence module docstring for a Python module at '{file_path}'.\n"
        f"The module contains these public symbols: {symbol_list}.\n"
        "Output ONLY the description text — no triple quotes, no headings.\n"
        "Use present tense and be concise."
    )

    client = anthropic.Anthropic()

    with client.messages.stream(
        model=_MODEL,
        max_tokens=150,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        for text in stream.text_stream:
            yield text


def is_ai_available() -> bool:
    """Check whether the Anthropic API key is configured.

    Returns:
        True if ANTHROPIC_API_KEY is set in the environment, False otherwise.
    """
    return bool(os.environ.get("ANTHROPIC_API_KEY"))
