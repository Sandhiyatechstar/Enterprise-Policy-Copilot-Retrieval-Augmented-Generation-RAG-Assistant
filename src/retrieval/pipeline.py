"""
Unified Retrieval Pipeline Facade for Enterprise Policy Copilot.

Stage 8+ Integration Interface:
Provides a clean, modular facade class `PolicyRetrieverPipeline` that encapsulates
the end-to-end retrieval flow:
1. Document Ingestion Integration: Accepts raw policy section records.
2. Chunking: Applies a chosen chunking strategy (default: section-aware).
3. Dual-Indexing:
   - Dense FAISS Indexing with L2-normalized Sentence Transformers embeddings.
   - Sparse Lexical Indexing with BM25Okapi.
4. Two-Stage Retrieval:
   - First-Stage: Hybrid search using Reciprocal Rank Fusion (RRF).
   - Second-Stage: Cross-Encoder re-ranking (if model is available or mocked).
5. Output Formatting: Returns ranked, structured chunks with complete metadata
   ready for direct prompt injection into the LLM synthesis module.

Strict Security:
- Operates locally on CPU.
- Zero external network dependencies.
- Models must be pre-loaded or locally cached; refuses unapproved downloads.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from src.retrieval.chunking import (
    chunk_policy_dataset,
    chunk_policy_dataset_section_aware,
    chunk_policy_dataset_sentence_window,
)
from src.retrieval.embeddings import (
    load_embedding_model,
    embed_chunks,
    get_embedding_dimension,
)
from src.retrieval.vector_store import (
    FAISSVectorStore,
    create_vector_store,
)
from src.retrieval.bm25_retriever import (
    BM25Retriever,
)
from src.retrieval.hybrid_retriever import (
    HybridRetriever,
)
from src.retrieval.reranker import (
    CrossEncoderReranker,
    is_model_cached,
)


class PolicyRetrieverPipeline:
    """Unified facade managing document indexing and hybrid retrieval for RAG."""

    def __init__(
        self,
        embedding_model: Optional[Any] = None,
        embedding_model_name: str = "sentence-transformers/all-mpnet-base-v2",
        chunk_strategy: str = "section_aware",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        window_size: int = 3,
        step_size: int = 1,
        rrf_k: int = 60,
        reranker: Optional[CrossEncoderReranker] = None,
        enable_reranking: bool = False,
    ) -> None:
        """Initialize PolicyRetrieverPipeline.

        Args:
            embedding_model: Pre-loaded embedding model instance (e.g. SentenceTransformer or mock).
                             If None, will be loaded from local cache using embedding_model_name.
            embedding_model_name: Name of model to load if embedding_model is None.
            chunk_strategy: Strategy to use: 'section_aware' (default), 'fixed_size', or 'sentence_window'.
            chunk_size: Target chunk size in characters for fixed_size and section_aware.
            chunk_overlap: Overlap in characters for fixed_size and section_aware.
            window_size: Number of sentences per window for sentence_window.
            step_size: Number of sentences to advance for sentence_window.
            rrf_k: Reciprocal Rank Fusion smoothing constant (default 60).
            reranker: Optional CrossEncoderReranker instance.
            enable_reranking: Whether to apply second-stage cross-encoder re-ranking.
        """
        valid_strategies = {"section_aware", "fixed_size", "sentence_window"}
        if chunk_strategy not in valid_strategies:
            raise ValueError(
                f"Invalid chunk_strategy '{chunk_strategy}'. Must be one of {valid_strategies}"
            )

        self.chunk_strategy: str = chunk_strategy
        self.chunk_size: int = chunk_size
        self.chunk_overlap: int = chunk_overlap
        self.window_size: int = window_size
        self.step_size: int = step_size
        self.rrf_k: int = rrf_k
        self.enable_reranking: bool = enable_reranking

        # Initialize or assign embedding model
        if embedding_model is not None:
            self.embedding_model = embedding_model
        else:
            self.embedding_model = load_embedding_model(embedding_model_name)

        # Indexing and retrieval components (populated during build_index)
        self.chunks: List[Dict[str, Any]] = []
        self.vector_store: Optional[FAISSVectorStore] = None
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None
        self.reranker: Optional[CrossEncoderReranker] = reranker

    @property
    def is_indexed(self) -> bool:
        """Return True if the pipeline currently contains an indexed corpus."""
        return (
            self.vector_store is not None
            and self.vector_store.total_vectors > 0
            and self.bm25_retriever is not None
            and self.bm25_retriever.total_chunks > 0
        )

    def build_index(self, policy_sections: Sequence[Dict[str, Any]]) -> int:
        """Chunk and index a collection of policy section records.

        Args:
            policy_sections: Sequence of section dictionaries containing at least:
                             'doc_id', 'document_title', 'section_heading', 'section_content'.

        Returns:
            Total number of chunks produced and indexed.

        Raises:
            ValueError: If policy_sections is empty or malformed.
        """
        if not isinstance(policy_sections, (list, tuple)):
            raise ValueError(f"policy_sections must be a list or tuple, got {type(policy_sections)}")

        if len(policy_sections) == 0:
            raise ValueError("policy_sections cannot be empty.")

        # 1. Chunking Phase
        sections_list = list(policy_sections)
        if self.chunk_strategy == "section_aware":
            self.chunks = chunk_policy_dataset_section_aware(
                sections_list,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        elif self.chunk_strategy == "fixed_size":
            self.chunks = chunk_policy_dataset(
                sections_list,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
        elif self.chunk_strategy == "sentence_window":
            self.chunks = chunk_policy_dataset_sentence_window(
                sections_list,
                window_size=self.window_size,
                step_size=self.step_size,
            )

        if not self.chunks:
            raise ValueError("Chunking produced 0 chunks from the provided policy sections.")

        # 2. Dense FAISS Indexing Phase
        # Prefer retrieval-enriched text if present on chunks, while preserving chunk_text
        index_text_key = "retrieval_text" if self.chunks and "retrieval_text" in self.chunks[0] else "chunk_text"

        embed_res = embed_chunks(
            chunks=self.chunks,
            model=self.embedding_model,
            text_key=index_text_key,
            batch_size=32,
            normalize=True,
        )

        self.vector_store = create_vector_store(
            embeddings=embed_res["embeddings"],
            metadata=embed_res["metadata"],
            chunk_ids=embed_res["chunk_ids"],
            dimension=embed_res["model_dim"],
            normalize=False,  # Already normalized by embed_chunks
        )

        # 3. Sparse BM25 Indexing Phase
        self.bm25_retriever = BM25Retriever(self.chunks, text_key=index_text_key)

        # 4. Construct Hybrid Retriever Facade
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_retriever=self.bm25_retriever,
            embedding_model=self.embedding_model,
            rrf_k=self.rrf_k,
        )

        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant chunks for a user query.

        Args:
            query: User search query string.
            top_k: Number of final results to return (must be > 0).
            candidate_k: Candidate pool size retrieved from each sub-retriever.

        Returns:
            List of ranked result dictionaries with metadata, scores, and chunk_text.

        Raises:
            RuntimeError: If search is called before build_index.
            ValueError: If query or parameters are invalid.
        """
        if not self.is_indexed or self.hybrid_retriever is None:
            raise RuntimeError(
                "Pipeline has not been indexed yet. Please call build_index(policy_sections) first."
            )

        if not isinstance(query, str):
            raise ValueError(f"query must be a string, got {type(query)}")

        if not query.strip():
            return []

        # Stage 1: Hybrid Retrieval (FAISS + BM25 via RRF)
        initial_candidates = self.hybrid_retriever.search(
            query=query,
            top_k=top_k if not self.enable_reranking else candidate_k,
            candidate_k=candidate_k,
        )

        # Stage 2: Optional Cross-Encoder Re-ranking
        if self.enable_reranking and self.reranker is not None and initial_candidates:
            candidates_to_return = self.reranker.rerank(
                query=query,
                candidates=initial_candidates,
                top_k=top_k,
                text_key="chunk_text",
            )
        else:
            candidates_to_return = initial_candidates[:top_k]

        # Ensure top-level convenience keys (chunk_text, doc_id, document_title, section_heading)
        # are populated for downstream LLM consumers while preserving full metadata dictionary
        formatted_results: List[Dict[str, Any]] = []
        for cand in candidates_to_return:
            res_item = dict(cand)
            meta = res_item.get("metadata", {})
            if isinstance(meta, dict):
                for field in ("chunk_text", "doc_id", "document_title", "section_heading"):
                    if field not in res_item and field in meta:
                        res_item[field] = meta[field]
            formatted_results.append(res_item)

        return formatted_results

    def save_index(self, directory: Union[str, Path], prefix: str = "pipeline_index") -> Tuple[str, str]:
        """Save the underlying FAISS index and metadata sidecar to disk.

        Args:
            directory: Directory to save index files.
            prefix: Filename prefix.

        Returns:
            Tuple of (index_path, metadata_path).
        """
        if self.vector_store is None:
            raise RuntimeError("Cannot save an empty index. Call build_index() first.")
        return self.vector_store.save(directory=directory, prefix=prefix)
