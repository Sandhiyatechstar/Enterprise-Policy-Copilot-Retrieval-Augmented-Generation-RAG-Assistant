"""
Cross-Encoder Re-ranking Module for Enterprise Policy Copilot.

Stage 7: Second-Stage Re-ranking using Cross-Encoder architectures.

Features:
- Jointly scores (query, chunk_text) pairs using a Cross-Encoder to compute
  deep, cross-attention semantic relevance.
- Operates on candidate chunks retrieved from Stage 6 Hybrid Retrieval (RRF).
- Adds separate `rerank_score` and `rerank_rank` fields without modifying
  or confusing original Stage 6 retrieval fields (`rrf_score`, `dense_rank`, `bm25_rank`).
- Enforces strict safety against unauthorized network downloads: verifies local
  Hugging Face cache first, refusing silent downloads unless `allow_download=True`.
- Reuses the loaded model instance across queries to avoid repetitive I/O overhead.
- Supports configurable `top_k`, configurable `batch_size`, and deterministic tie-breaking.
- Handles empty queries, empty candidate pools, and missing text keys safely.
- Zero mutation of input candidate dictionaries.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


def is_model_cached(model_name: str) -> bool:
    """Check if a Hugging Face model repository snapshot exists in the local HF hub cache.

    Args:
        model_name: Hugging Face model ID (e.g., 'cross-encoder/ms-marco-MiniLM-L-6-v2')
                    or local directory path.

    Returns:
        True if the model is locally cached or is a valid local directory; False otherwise.
    """
    if not model_name or not isinstance(model_name, str):
        return False

    # 1. Direct local file or directory
    if os.path.isdir(model_name):
        return True

    # 2. Check standard Hugging Face cache directory
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    hub_dir = Path(hf_home) / "hub"
    if not hub_dir.exists():
        return False

    # HF repo naming convention: models--<org>--<repo> or models--<repo>
    clean_name = model_name.replace("/", "--")
    repo_dir_name = f"models--{clean_name}"
    model_dir = hub_dir / repo_dir_name

    if model_dir.exists() and (model_dir / "snapshots").exists():
        snapshots = list((model_dir / "snapshots").glob("*"))
        if snapshots:
            return True

    return False


def load_cross_encoder_model(
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device: str = "cpu",
    allow_download: bool = False,
) -> Any:
    """Safely load a local CrossEncoder model.

    Args:
        model_name: Model identifier or local path.
        device: Device to use for inference ('cpu', 'cuda', etc.).
        allow_download: Whether to permit downloading weights if not in local cache.

    Returns:
        Loaded CrossEncoder model instance.

    Raises:
        ValueError: If model_name is invalid.
        FileNotFoundError: If model is not cached and allow_download is False.
        RuntimeError: If model loading fails.
    """
    if not model_name or not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    model_name = model_name.strip()

    if not allow_download and not is_model_cached(model_name):
        raise FileNotFoundError(
            f"Cross-Encoder model '{model_name}' was not found in the local cache, "
            f"and allow_download is set to False. Model download requires explicit user permission."
        )

    from sentence_transformers import CrossEncoder

    try:
        model = CrossEncoder(model_name, device=device)
        return model
    except Exception as e:
        raise RuntimeError(f"Failed to load CrossEncoder model '{model_name}': {e}") from e


class CrossEncoderReranker:
    """Re-ranks candidate chunks using a Cross-Encoder scoring model."""

    def __init__(
        self,
        model: Optional[Any] = None,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 16,
        allow_download: bool = False,
    ) -> None:
        """Initialize CrossEncoderReranker.

        Args:
            model: Optional pre-loaded CrossEncoder instance or compatible mock.
            model_name: Model identifier if model is to be loaded.
            device: Inference device ('cpu', etc.).
            batch_size: Batch size for model inference (must be > 0).
            allow_download: Whether to permit network download if model is not loaded/cached.

        Raises:
            ValueError: If batch_size <= 0.
            FileNotFoundError: If model is not passed, not cached, and allow_download is False.
        """
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}")

        self.model_name: str = model_name
        self.device: str = device
        self.batch_size: int = batch_size
        self.allow_download: bool = allow_download

        if model is not None:
            self.model: Any = model
        else:
            self.model = load_cross_encoder_model(
                model_name=model_name,
                device=device,
                allow_download=allow_download,
            )

    def rerank(
        self,
        query: str,
        candidates: Sequence[Dict[str, Any]],
        top_k: Optional[int] = None,
        text_key: str = "chunk_text",
    ) -> List[Dict[str, Any]]:
        """Re-rank candidate chunk dictionaries based on cross-encoder question-chunk relevance.

        Args:
            query: User search query string.
            candidates: Sequence of candidate chunk dictionaries (from Stage 6 hybrid search).
            top_k: Number of re-ranked chunks to return. If None, returns all candidates.
            text_key: Dictionary key inside candidate dict (or inside candidate['metadata'])
                      containing the chunk text.

        Returns:
            List of re-ranked result dictionaries ordered by rerank_score descending:
                - 'chunk_id': Stable chunk identifier string
                - 'rerank_rank': 1-based integer rank from re-ranking
                - 'rerank_score': Float cross-encoder relevance score
                - All existing Stage 6 fields preserved (rrf_score, dense_rank, bm25_rank, metadata, etc.)

        Raises:
            ValueError: If query is not a string, top_k <= 0, or candidates is not a sequence.
        """
        if not isinstance(query, str):
            raise ValueError(f"query must be a string, got {type(query)}")

        if not isinstance(candidates, (list, tuple)):
            raise ValueError(f"candidates must be a list or tuple of dicts, got {type(candidates)}")

        if top_k is not None:
            if not isinstance(top_k, int) or top_k <= 0:
                raise ValueError(f"top_k must be a positive integer, got {top_k}")

        # Empty query or empty candidate list handling
        if not query.strip() or len(candidates) == 0:
            return []

        # Validate candidates and construct (query, chunk_text) pairs
        pairs: List[Tuple[str, str]] = []
        clean_candidates: List[Dict[str, Any]] = []

        for i, cand in enumerate(candidates):
            if not isinstance(cand, dict):
                raise ValueError(f"Candidate at index {i} is not a dictionary.")

            # Resolve chunk text: check top-level or inside 'metadata' dict
            chunk_text = ""
            if text_key in cand:
                chunk_text = cand[text_key]
            elif "metadata" in cand and isinstance(cand["metadata"], dict) and text_key in cand["metadata"]:
                chunk_text = cand["metadata"][text_key]
            else:
                raise ValueError(
                    f"Candidate at index {i} (id: {cand.get('chunk_id')}) lacks text key '{text_key}'."
                )

            if not isinstance(chunk_text, str):
                raise ValueError(f"Chunk text at index {i} must be a string, got {type(chunk_text)}")

            # Deep copy candidate record so original is never mutated
            clean_cand = dict(cand)
            if "metadata" in clean_cand and isinstance(clean_cand["metadata"], dict):
                clean_cand["metadata"] = dict(clean_cand["metadata"])

            clean_candidates.append(clean_cand)
            pairs.append((query.strip(), chunk_text))

        # Predict relevance scores with CrossEncoder
        raw_scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        if not isinstance(raw_scores, (list, np.ndarray)):
            raw_scores = [raw_scores]

        # Attach rerank_score to each candidate
        scored_items: List[Dict[str, Any]] = []
        for cand, score in zip(clean_candidates, raw_scores):
            cand_item = dict(cand)
            cand_item["rerank_score"] = float(score)
            scored_items.append(cand_item)

        # Deterministic sorting:
        # Primary: rerank_score descending
        # Secondary: chunk_id ascending (tie-breaker)
        scored_items.sort(key=lambda item: (-item["rerank_score"], str(item.get("chunk_id", ""))))

        # Apply top_k truncation if specified
        actual_limit = top_k if top_k is not None else len(scored_items)
        truncated_items = scored_items[:actual_limit]

        # Assign 1-based rerank_rank
        results: List[Dict[str, Any]] = []
        for rank_idx, item in enumerate(truncated_items, start=1):
            item_out = dict(item)
            item_out["rerank_rank"] = rank_idx
            item_out["rerank_score"] = round(item_out["rerank_score"], 4)
            results.append(item_out)

        return results
