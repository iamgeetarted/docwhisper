"""Tests for the docwhisper TF-IDF embedder module.

Verifies that the pure-NumPy TF-IDF index correctly orders search
results by semantic relevance and handles edge cases gracefully.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from docwhisper.scanner import CodeSymbol
from docwhisper.embedder import build_index, search, embed_symbols, TFIDFIndex


def _make_symbol(
    name: str,
    kind: str = "function",
    docstring: str = "",
    args: list[str] | None = None,
    return_annotation: str = "",
) -> CodeSymbol:
    """Helper to create a minimal CodeSymbol for testing."""
    return CodeSymbol(
        name=name,
        qualname=name,
        kind=kind,
        lineno=1,
        file=Path("fake.py"),
        args=args or [],
        return_annotation=return_annotation,
        docstring=docstring,
        is_public=not name.startswith("_"),
    )


# ---------------------------------------------------------------------------
# Basic index building
# ---------------------------------------------------------------------------

def test_build_index_returns_tfidf_index():
    """build_index returns a TFIDFIndex with correct shapes."""
    symbols = [
        _make_symbol("parse_html", docstring="Parse HTML content from a URL."),
        _make_symbol("read_file", docstring="Read text from a file on disk."),
    ]
    index = build_index(symbols)

    assert isinstance(index, TFIDFIndex)
    assert index.matrix.shape[0] == 2
    assert index.matrix.shape[1] == len(index.vocab)
    assert len(index.symbols) == 2


def test_build_index_empty_symbols():
    """build_index on empty input returns an empty index without error."""
    index = build_index([])
    assert index.matrix.size == 0
    assert index.vocab == {}
    assert len(index.symbols) == 0


def test_rows_are_l2_normalized():
    """Each row of the TF-IDF matrix should have unit L2 norm (or be zero)."""
    symbols = [
        _make_symbol("tokenize", docstring="Split text into tokens."),
        _make_symbol("embed", docstring="Compute embedding vectors."),
        _make_symbol("cluster", docstring="Group similar vectors together."),
    ]
    index = build_index(symbols)
    norms = np.linalg.norm(index.matrix, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-10)


# ---------------------------------------------------------------------------
# Semantic ordering tests
# ---------------------------------------------------------------------------

def test_search_returns_most_relevant_first():
    """The top result should be the symbol most semantically similar to the query."""
    symbols = [
        _make_symbol(
            "parse_html",
            docstring="Parse HTML content and extract elements from a webpage.",
            args=["url"],
        ),
        _make_symbol(
            "calculate_tax",
            docstring="Calculate the tax amount for a given income value.",
            args=["income", "rate"],
            return_annotation="float",
        ),
        _make_symbol(
            "connect_database",
            docstring="Connect to a PostgreSQL database and return a connection object.",
            args=["host", "port"],
        ),
    ]
    index = build_index(symbols)

    results = search("parse html webpage", symbols, index, top_k=3)
    assert len(results) > 0
    # parse_html should be the top hit for an HTML-related query
    top_score, top_symbol = results[0]
    assert top_symbol.name == "parse_html"


def test_search_database_query():
    """A database-related query should surface the database symbol first."""
    symbols = [
        _make_symbol("render_template", docstring="Render a Jinja2 HTML template."),
        _make_symbol("connect_db", docstring="Connect to a database and return connection."),
        _make_symbol("send_email", docstring="Send an email to the specified recipient."),
    ]
    index = build_index(symbols)

    results = search("database connection", symbols, index, top_k=3)
    assert results[0][1].name == "connect_db"


def test_search_top_k_limits_results():
    """top_k correctly caps the number of results returned."""
    symbols = [
        _make_symbol(f"func_{i}", docstring=f"Function number {i} does something.")
        for i in range(10)
    ]
    index = build_index(symbols)
    results = search("function something", symbols, index, top_k=3)
    assert len(results) <= 3


def test_search_threshold_filters_low_scores():
    """Results below the threshold are excluded."""
    symbols = [
        _make_symbol("alpha", docstring="Alpha function processes alpha values."),
        _make_symbol("totally_unrelated", docstring="xyz qrs lmn opq."),
    ]
    index = build_index(symbols)

    # Use a high threshold — unrelated symbol should be excluded
    results = search("alpha processing", symbols, index, top_k=5, threshold=0.3)
    names = [sym.name for _, sym in results]
    assert "alpha" in names
    # The unrelated symbol might or might not pass depending on exact scores,
    # but all returned scores must be >= threshold
    for score, _ in results:
        assert score >= 0.3


def test_search_empty_query_returns_empty():
    """An empty or whitespace query yields no results."""
    symbols = [_make_symbol("foo", docstring="Does foo things.")]
    index = build_index(symbols)

    results = search("", symbols, index)
    assert results == []

    results = search("   ", symbols, index)
    assert results == []


def test_search_no_symbols_returns_empty():
    """Searching with no symbols returns an empty list."""
    index = build_index([])
    results = search("anything", [], index)
    assert results == []


def test_search_scores_descending_order():
    """Returned results are always sorted by descending score."""
    symbols = [
        _make_symbol("load_config", docstring="Load configuration from a YAML file."),
        _make_symbol("save_config", docstring="Save configuration data to disk."),
        _make_symbol("parse_config", docstring="Parse configuration entries and validate."),
        _make_symbol("delete_user", docstring="Remove a user from the database."),
    ]
    index = build_index(symbols)
    results = search("config file loading", symbols, index, top_k=4)

    scores = [score for score, _ in results]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# embed_symbols convenience function
# ---------------------------------------------------------------------------

def test_embed_symbols_returns_index_and_matrix():
    """embed_symbols returns (TFIDFIndex, ndarray) with consistent shapes."""
    symbols = [
        _make_symbol("tokenize", docstring="Split text into tokens."),
        _make_symbol("vectorize", docstring="Convert tokens to feature vectors."),
    ]
    index, matrix = embed_symbols(symbols)

    assert isinstance(index, TFIDFIndex)
    assert isinstance(matrix, np.ndarray)
    assert matrix.shape == index.matrix.shape
    assert matrix.shape[0] == 2


# ---------------------------------------------------------------------------
# query_vector tests
# ---------------------------------------------------------------------------

def test_query_vector_zero_for_unknown_terms():
    """query_vector returns a zero vector when all query terms are OOV."""
    symbols = [_make_symbol("foo", docstring="Only contains the word foo.")]
    index = build_index(symbols)

    vec = index.query_vector("zzz_unknown_term_xyz")
    # All weights should be zero since the token isn't in vocab
    assert np.all(vec == 0.0)


def test_query_vector_nonzero_for_known_terms():
    """query_vector has nonzero entries for tokens present in the vocabulary."""
    symbols = [_make_symbol("tokenize", docstring="Splits text into tokens for processing.")]
    index = build_index(symbols)

    vec = index.query_vector("tokenize text")
    assert np.any(vec != 0.0)
