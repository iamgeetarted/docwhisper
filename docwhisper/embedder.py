"""TF-IDF semantic vector search for Python code symbols.

Implements TF-IDF vectorization and cosine similarity search using
only NumPy — no scikit-learn or other ML frameworks required.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

import numpy as np

from .scanner import CodeSymbol


# ---------------------------------------------------------------------------
# Text pre-processing
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric tokens.

    Splits camelCase and snake_case identifiers into sub-tokens so that
    e.g. 'scanFile' and 'scan_file' share the token 'scan'.

    Args:
        text: Raw text to tokenize.

    Returns:
        A list of lowercase token strings.
    """
    # Split on non-word chars first
    raw_tokens = _TOKEN_RE.findall(text)
    tokens: list[str] = []
    for tok in raw_tokens:
        # Split camelCase
        parts = re.sub(r"([A-Z])", r"_\1", tok).split("_")
        tokens.extend(p.lower() for p in parts if p)
    return tokens


def _symbol_to_text(symbol: CodeSymbol) -> str:
    """Build a single text representation of a code symbol.

    Combines the symbol's name, kind, arguments, and docstring into
    a single text blob for TF-IDF vectorization.

    Args:
        symbol: The code symbol to convert.

    Returns:
        A plain-text string representing all textual features of the symbol.
    """
    parts = [
        symbol.qualname,
        symbol.kind,
        " ".join(symbol.args),
        symbol.return_annotation,
        symbol.docstring,
    ]
    return " ".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# TF-IDF implementation (NumPy only)
# ---------------------------------------------------------------------------

class TFIDFIndex:
    """A simple TF-IDF vector index over code symbols.

    Attributes:
        vocab: Mapping from token to column index.
        idf: Array of IDF weights, one per vocabulary term.
        matrix: TF-IDF matrix of shape (n_symbols, vocab_size).
        symbols: The original list of symbols in row order.
    """

    def __init__(
        self,
        vocab: dict[str, int],
        idf: np.ndarray,
        matrix: np.ndarray,
        symbols: list[CodeSymbol],
    ) -> None:
        self.vocab = vocab
        self.idf = idf
        self.matrix = matrix
        self.symbols = symbols

    def query_vector(self, query: str) -> np.ndarray:
        """Compute a TF-IDF vector for an arbitrary query string.

        Args:
            query: The search query text.

        Returns:
            A 1-D numpy array of TF-IDF weights aligned with self.vocab.
        """
        tokens = _tokenize(query)
        if not tokens:
            return np.zeros(len(self.vocab))

        tf_counts = Counter(tokens)
        total = len(tokens)
        vec = np.zeros(len(self.vocab))
        for token, count in tf_counts.items():
            if token in self.vocab:
                col = self.vocab[token]
                tf = count / total
                vec[col] = tf * self.idf[col]
        return vec


def build_index(symbols: list[CodeSymbol]) -> TFIDFIndex:
    """Build a TF-IDF index from a list of code symbols.

    Uses logarithmically-smoothed IDF weights and L2-normalized TF-IDF
    row vectors so that cosine similarity reduces to a dot product.

    Args:
        symbols: A list of CodeSymbol objects to index.

    Returns:
        A TFIDFIndex ready for cosine-similarity queries.
    """
    if not symbols:
        return TFIDFIndex({}, np.array([]), np.zeros((0, 0)), [])

    # Tokenize each document
    docs: list[list[str]] = [_tokenize(_symbol_to_text(s)) for s in symbols]

    # Build vocabulary
    all_tokens: set[str] = set()
    for doc in docs:
        all_tokens.update(doc)
    vocab: dict[str, int] = {tok: i for i, tok in enumerate(sorted(all_tokens))}
    V = len(vocab)
    N = len(symbols)

    # Compute raw TF matrix  (N × V)
    tf_matrix = np.zeros((N, V), dtype=np.float64)
    for row, doc in enumerate(docs):
        total = len(doc)
        if total == 0:
            continue
        counts = Counter(doc)
        for token, cnt in counts.items():
            col = vocab[token]
            tf_matrix[row, col] = cnt / total

    # Compute IDF:  log((1 + N) / (1 + df)) + 1  (sklearn-style smooth IDF)
    df = np.count_nonzero(tf_matrix, axis=0).astype(np.float64)
    idf = np.log((1.0 + N) / (1.0 + df)) + 1.0

    # TF-IDF matrix
    tfidf = tf_matrix * idf  # broadcast over columns

    # L2-normalize rows so cosine similarity == dot product
    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid division by zero for empty docs
    tfidf_normed = tfidf / norms

    return TFIDFIndex(vocab=vocab, idf=idf, matrix=tfidf_normed, symbols=symbols)


# ---------------------------------------------------------------------------
# Public search API
# ---------------------------------------------------------------------------

def embed_symbols(symbols: list[CodeSymbol]) -> tuple[TFIDFIndex, np.ndarray]:
    """Build a TF-IDF index and return the embedding matrix.

    Args:
        symbols: A list of CodeSymbol objects to embed.

    Returns:
        A tuple (index, matrix) where matrix is the L2-normalized TF-IDF
        matrix with shape (len(symbols), vocab_size).
    """
    index = build_index(symbols)
    return index, index.matrix


def search(
    query: str,
    symbols: list[CodeSymbol],
    index: TFIDFIndex,
    top_k: int = 5,
    threshold: float = 0.0,
) -> list[tuple[float, CodeSymbol]]:
    """Search for code symbols semantically similar to a query.

    Computes cosine similarity between the query vector and all symbol
    vectors in the TF-IDF index, then returns the top-k matches above
    the similarity threshold.

    Args:
        query: The natural-language search query.
        symbols: The list of symbols corresponding to the index rows.
        index: A TFIDFIndex built with build_index() or embed_symbols().
        top_k: Maximum number of results to return (default 5).
        threshold: Minimum cosine similarity score (default 0.0).

    Returns:
        A list of (score, symbol) tuples sorted by descending similarity,
        filtered to scores >= threshold.
    """
    if not symbols or index.matrix.size == 0:
        return []

    q_vec = index.query_vector(query)
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return []
    q_vec = q_vec / q_norm

    # Cosine similarity == dot product (rows already L2-normalized)
    scores: np.ndarray = index.matrix @ q_vec

    # Rank and filter
    ranked = sorted(
        ((float(scores[i]), symbols[i]) for i in range(len(symbols))),
        key=lambda x: x[0],
        reverse=True,
    )
    return [(score, sym) for score, sym in ranked if score >= threshold][:top_k]
