"""
Hybrid Retrieval Module for Enterprise Policy Copilot.

Stage 6: Combining Dense FAISS Vector Search with Sparse BM25 Keyword Search
using Reciprocal Rank Fusion (RRF).

Formula:
    RRF_score(d) = sum_{r in retrievers} ( 1 / (k + rank_r(d)) )

Features:
- Merges candidate result lists from dense (FAISS) and sparse (BM25) retrievers.
- Uses stable chunk IDs (chunk_id) to deduplicate and join records.
- Operates strictly on relative rank positions, eliminating scale mismatch between
  cosine similarity scores (typically 0.0 to 1.0) and unbounded BM25 scores.
- Configurable RRF smoothing constant k (default k = 60).
- Retains individual component ranks and raw component scores when available.
- Handles chunks found by only one retriever cleanly (unmatched rank is omitted).
- Deterministic ordering: primary key = -rrf_score, secondary tie-breaker = chunk_id.
- Safe validation of all input parameters (k > 0, top_k > 0, candidate_k > 0).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union
import numpy as np

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_store import FAISSVectorStore
from src.retrieval.embeddings import embed_texts


def reciprocal_rank_fusion(
    ranked_lists: List[List[Dict[str, Any]]],
    retriever_names: Optional[List[str]] = None,
    k: int = 60,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    Args:
        ranked_lists: List of ranked result lists. Each item is a list of result dicts,
                      where each dict contains at least 'chunk_id' and optionally 'score',
                      'rank', and 'metadata'.
        retriever_names: Optional names corresponding to each ranked list (e.g., ['dense', 'bm25']).
        k: Smoothing constant for RRF. Must be a positive integer (standard default is 60).
        top_k: Number of final merged results to return. Must be a positive integer.

    Returns:
        List of merged result dictionaries sorted by RRF score descending:
            - 'rank': Final 1-based integer rank
            - 'chunk_id': Stable chunk identifier string
            - 'rrf_score': Float combined RRF score
            - 'dense_rank': 1-based rank from dense retriever (or None if not retrieved)
            - 'bm25_rank': 1-based rank from BM25 retriever (or None if not retrieved)
            - 'dense_score': Raw score from dense retriever (or None)
            - 'bm25_score': Raw score from BM25 retriever (or None)
            - 'metadata': Preserved chunk metadata dictionary

    Raises:
        ValueError: If k <= 0, top_k <= 0, or ranked_lists is not a list.
    """
    if not isinstance(ranked_lists, list):
        raise ValueError(f"ranked_lists must be a list of lists, got {type(ranked_lists)}")

    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"RRF parameter k must be a positive integer, got {k}")

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k}")

    if not ranked_lists:
        return []

    if retriever_names is None:
        retriever_names = [f"retriever_{i}" for i in range(len(ranked_lists))]
    elif len(retriever_names) != len(ranked_lists):
        raise ValueError(
            f"Length of retriever_names ({len(retriever_names)}) must match "
            f"length of ranked_lists ({len(ranked_lists)})"
        )

    # Accumulator dict: chunk_id -> aggregate record
    records: Dict[str, Dict[str, Any]] = {}

    for list_idx, (r_list, r_name) in enumerate(zip(ranked_lists, retriever_names)):
        if not r_list:
            continue

        for item_idx, item in enumerate(r_list):
            if not isinstance(item, dict):
                raise ValueError(f"Item in ranked list '{r_name}' is not a dict: {item}")

            cid = str(item.get("chunk_id", ""))
            if not cid:
                raise ValueError(f"Item in ranked list '{r_name}' is missing a non-empty 'chunk_id'.")

            # Determine rank: use 1-based rank from dict if available, else 1-based index
            rank_val = int(item.get("rank", item_idx + 1))
            score_val = item.get("score")

            # Calculate RRF component: 1 / (k + rank)
            rrf_contrib = 1.0 / (k + rank_val)

            if cid not in records:
                records[cid] = {
                    "chunk_id": cid,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                    "dense_score": None,
                    "bm25_score": None,
                    "metadata": dict(item.get("metadata", {})),
                }

            records[cid]["rrf_score"] += rrf_contrib

            # Populate component ranks and scores according to retriever name
            is_dense = "dense" in r_name.lower() or "vector" in r_name.lower()
            is_bm25 = "bm25" in r_name.lower() or "sparse" in r_name.lower()

            if is_dense:
                records[cid]["dense_rank"] = rank_val
                records[cid]["dense_score"] = float(score_val) if score_val is not None else None
            elif is_bm25:
                records[cid]["bm25_rank"] = rank_val
                records[cid]["bm25_score"] = float(score_val) if score_val is not None else None
            else:
                # Custom named retriever fallback
                records[cid][f"{r_name}_rank"] = rank_val
                records[cid][f"{r_name}_score"] = float(score_val) if score_val is not None else None

            # Merge any richer metadata if not yet populated
            if not records[cid]["metadata"] and item.get("metadata"):
                records[cid]["metadata"] = dict(item["metadata"])

    if not records:
        return []

    # Sort deterministically:
    # 1. Primary: rrf_score descending
    # 2. Secondary: chunk_id ascending (tie-breaker)
    sorted_records = sorted(
        records.values(),
        key=lambda rec: (-rec["rrf_score"], rec["chunk_id"]),
    )

    # Assign final merged ranks and truncate to top_k
    final_results: List[Dict[str, Any]] = []
    for final_rank, rec in enumerate(sorted_records[:top_k], start=1):
        rec_copy = dict(rec)
        rec_copy["rank"] = final_rank
        rec_copy["rrf_score"] = round(rec_copy["rrf_score"], 6)
        final_results.append(rec_copy)

    return final_results


class HybridRetriever:
    """Orchestrates hybrid retrieval combining FAISS dense vector search and BM25 sparse search."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        bm25_retriever: BM25Retriever,
        embedding_model: Any,
        rrf_k: int = 60,
    ) -> None:
        """Initialize HybridRetriever.

        Args:
            vector_store: Instantiated and populated FAISSVectorStore instance.
            bm25_retriever: Instantiated and populated BM25Retriever instance.
            embedding_model: Loaded SentenceTransformer or mock model for query encoding.
            rrf_k: Reciprocal Rank Fusion smoothing constant (default 60).

        Raises:
            ValueError: If any component is None or rrf_k <= 0.
        """
        if vector_store is None:
            raise ValueError("vector_store cannot be None.")
        if bm25_retriever is None:
            raise ValueError("bm25_retriever cannot be None.")
        if embedding_model is None:
            raise ValueError("embedding_model cannot be None.")
        if not isinstance(rrf_k, int) or rrf_k <= 0:
            raise ValueError(f"rrf_k must be a positive integer, got {rrf_k}")

        self.vector_store: FAISSVectorStore = vector_store
        self.bm25_retriever: BM25Retriever = bm25_retriever
        self.embedding_model: Any = embedding_model
        self.rrf_k: int = rrf_k

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """Perform hybrid search over indexed policy chunks using RRF.

        Args:
            query: User search query string.
            top_k: Number of final fused results to return.
            candidate_k: Number of candidates to retrieve from each retriever before fusion.

        Returns:
            List of fused result dictionaries ordered by RRF score.

        Raises:
            ValueError: If query is not a string, or top_k <= 0, or candidate_k <= 0.
        """
        if not isinstance(query, str):
            raise ValueError(f"query must be a string, got {type(query)}")
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")
        if not isinstance(candidate_k, int) or candidate_k <= 0:
            raise ValueError(f"candidate_k must be a positive integer, got {candidate_k}")

        # Empty or whitespace query
        if not query.strip():
            return []

        # 1. Retrieve candidates from BM25 sparse retriever
        bm25_results = self.bm25_retriever.search(query, top_k=candidate_k)

        # 2. Retrieve candidates from FAISS dense retriever
        query_emb, _ = embed_texts([query], self.embedding_model, normalize=True)
        dense_results = self.vector_store.search(
            query_emb,
            k=candidate_k,
            normalize_query=False,  # already normalized above
        )

        # 3. Fuse rankings via Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(
            ranked_lists=[dense_results, bm25_results],
            retriever_names=["dense", "bm25"],
            k=self.rrf_k,
            top_k=top_k,
        )

        return fused
