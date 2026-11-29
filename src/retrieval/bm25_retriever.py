"""
BM25 Keyword Retrieval Module for Enterprise Policy Copilot.

Stage 6: Sparse Lexical Retrieval using rank-bm25.

Features:
- Tokenizes documents and queries using a clean, reproducible alphanumeric tokenizer.
- Handles lowercasing, punctuation stripping, and token frequency safely.
- Indexes chunk dictionaries and preserves all original chunk metadata.
- Returns top-k ranked results with BM25 scores, ranks, and stable chunk_ids.
- Safely handles empty queries, empty chunk collections, and unseen terms.
- Deterministic sorting: higher score first, with chunk_id as tie-breaker.
- Zero data mutation: original chunk dictionaries remain unmodified.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from rank_bm25 import BM25Okapi


def simple_tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric words.

    Args:
        text: Raw text string to tokenize.

    Returns:
        List of lowercase string tokens.
    """
    if not text or not isinstance(text, str):
        return []
    # Match alphanumeric sequences (words and numbers like 2.1 or 5)
    tokens = re.findall(r"\b[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?\b", text.lower())
    return tokens


class BM25Retriever:
    """In-memory BM25 Okapi retriever for document chunks."""

    def __init__(
        self,
        chunks: Optional[Sequence[Dict[str, Any]]] = None,
        text_key: str = "chunk_text",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Initialize BM25 retriever.

        Args:
            chunks: Optional list of chunk dictionaries to index immediately.
            text_key: Key in chunk dictionary containing the text to index.
            k1: BM25 term frequency saturation parameter.
            b: BM25 document length normalization parameter.

        Raises:
            ValueError: If k1 < 0 or b < 0 or b > 1.
        """
        if k1 < 0:
            raise ValueError(f"BM25 parameter k1 must be non-negative, got {k1}")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"BM25 parameter b must be between 0.0 and 1.0, got {b}")

        self.text_key: str = text_key
        self.k1: float = float(k1)
        self.b: float = float(b)

        self.chunks: List[Dict[str, Any]] = []
        self.corpus_tokens: List[List[str]] = []
        self.bm25: Optional[BM25Okapi] = None

        if chunks:
            self.index_chunks(chunks)

    @property
    def total_chunks(self) -> int:
        """Return total number of indexed chunks."""
        return len(self.chunks)

    def index_chunks(self, chunks: Sequence[Dict[str, Any]]) -> int:
        """Index or re-index a sequence of chunk dictionaries.

        Args:
            chunks: Sequence of chunk dictionaries.

        Returns:
            Number of indexed chunks.

        Raises:
            ValueError: If chunks is not a sequence or if chunks lack text_key.
        """
        if not isinstance(chunks, (list, tuple)):
            raise ValueError(f"chunks must be a list or tuple of dictionaries, got {type(chunks)}")

        self.chunks = []
        self.corpus_tokens = []
        self.bm25 = None

        if len(chunks) == 0:
            return 0

        for i, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise ValueError(f"Chunk at index {i} is not a dictionary.")
            if self.text_key not in chunk:
                raise ValueError(f"Chunk at index {i} does not contain text_key '{self.text_key}'.")

            text_val = chunk[self.text_key]
            if not isinstance(text_val, str):
                raise ValueError(f"Chunk text at index {i} must be a string, got {type(text_val)}.")

            # Preserve metadata as a shallow copy so original chunk is never mutated
            self.chunks.append(dict(chunk))
            tokens = simple_tokenize(text_val)
            self.corpus_tokens.append(tokens)

        # Initialize BM25Okapi from rank-bm25
        self.bm25 = BM25Okapi(self.corpus_tokens, k1=self.k1, b=self.b)
        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks matching the query using BM25 scoring.

        Args:
            query: User search query string.
            top_k: Maximum number of results to return (must be > 0).

        Returns:
            List of result dictionaries sorted by BM25 score descending:
                - 'chunk_id': Stable chunk identifier string
                - 'score': BM25 score float (>= 0.0)
                - 'rank': 1-based integer rank
                - 'metadata': Preserved chunk dictionary

        Raises:
            ValueError: If top_k <= 0 or query is not a string.
        """
        if not isinstance(query, str):
            raise ValueError(f"query must be a string, got {type(query)}")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        if self.total_chunks == 0 or self.bm25 is None:
            return []

        query_tokens = simple_tokenize(query)
        if not query_tokens:
            # Empty or punctuation-only query returns no matches
            return []

        # Get scores across all indexed documents
        raw_scores = self.bm25.get_scores(query_tokens)

        # Build candidate items
        candidates: List[Dict[str, Any]] = []
        for idx, score in enumerate(raw_scores):
            chunk = self.chunks[idx]
            cid = str(chunk.get("chunk_id", f"chunk_{idx}"))
            candidates.append({
                "chunk_id": cid,
                "score": float(score),
                "metadata": dict(chunk),
            })

        # Sort deterministically: highest score first, stable chunk_id ascending as tie-breaker
        candidates.sort(key=lambda item: (-item["score"], item["chunk_id"]))

        # Limit to top_k and assign 1-based ranks
        results: List[Dict[str, Any]] = []
        for rank_idx, item in enumerate(candidates[:top_k], start=1):
            results.append({
                "rank": rank_idx,
                "chunk_id": item["chunk_id"],
                "score": round(item["score"], 4),
                "metadata": item["metadata"],
            })

        return results
