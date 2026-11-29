"""Retrieval module for Enterprise Policy Copilot."""
from src.retrieval.chunking import (
    build_retrieval_text,
    fixed_size_chunk,
    chunk_policy_section,
    chunk_policy_dataset,
    section_aware_chunk,
    chunk_policy_section_section_aware,
    chunk_policy_dataset_section_aware,
    split_into_sentences,
    sentence_window_chunk,
    chunk_policy_section_sentence_window,
    chunk_policy_dataset_sentence_window,
)
from src.retrieval.embeddings import (
    load_embedding_model,
    get_embedding_dimension,
    normalize_embeddings,
    validate_embeddings,
    embed_texts,
    embed_chunks,
)
from src.retrieval.vector_store import (
    FAISSVectorStore,
    create_vector_store,
)
from src.retrieval.bm25_retriever import (
    simple_tokenize,
    BM25Retriever,
)
from src.retrieval.hybrid_retriever import (
    reciprocal_rank_fusion,
    HybridRetriever,
)
from src.retrieval.reranker import (
    is_model_cached,
    load_cross_encoder_model,
    CrossEncoderReranker,
)
from src.retrieval.pipeline import (
    PolicyRetrieverPipeline,
)
from src.retrieval.evaluation import (
    compute_recall_at_k,
    compute_reciprocal_rank,
    compute_hit_at_k,
    compute_precision_at_k,
    evaluate_question,
    evaluate_dataset,
)
from src.retrieval.query_understanding import (
    QueryNormalizer,
    NormalizedQuery,
    normalize_policy_query,
)

__all__ = [
    # Chunking
    "fixed_size_chunk",
    "chunk_policy_section",
    "chunk_policy_dataset",
    "section_aware_chunk",
    "chunk_policy_section_section_aware",
    "chunk_policy_dataset_section_aware",
    "split_into_sentences",
    "sentence_window_chunk",
    "chunk_policy_section_sentence_window",
    "chunk_policy_dataset_sentence_window",
    # Embeddings
    "load_embedding_model",
    "get_embedding_dimension",
    "normalize_embeddings",
    "validate_embeddings",
    "embed_texts",
    "embed_chunks",
    # Vector Store
    "FAISSVectorStore",
    "create_vector_store",
    # BM25 Lexical Retrieval
    "simple_tokenize",
    "BM25Retriever",
    # Hybrid Retrieval & RRF
    "reciprocal_rank_fusion",
    "HybridRetriever",
    # Cross-Encoder Re-ranking
    "is_model_cached",
    "load_cross_encoder_model",
    "CrossEncoderReranker",
    # Unified Pipeline Facade
    "PolicyRetrieverPipeline",
    # Evaluation Metrics
    "compute_recall_at_k",
    "compute_reciprocal_rank",
    "compute_hit_at_k",
    "compute_precision_at_k",
    "evaluate_question",
    "evaluate_dataset",
    # Query Understanding
    "QueryNormalizer",
    "NormalizedQuery",
    "normalize_policy_query",
]
