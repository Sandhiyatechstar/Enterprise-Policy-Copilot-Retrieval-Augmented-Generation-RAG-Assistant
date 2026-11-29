"""
Enterprise Policy Copilot — Unified End-to-End RAG Pipeline Facade.

This module provides the central coordinator class `EnterprisePolicyCopilot` that orchestrates:
1. Document Ingestion & Pluggable OCR (`DocumentIngestionPipeline`)
2. Document Register & Policy Version Management (`DocumentRegister`, `PolicyVersionManager`)
3. Hybrid Chunking & Dual-Indexing (`PolicyRetrieverPipeline`)
4. Grounded Answer Generation & Safety Guardrails (`PolicyAnswerGenerator`, `MockLLMClient`)

Strict Security & Operational Constraints:
- Uses only synthetic policy data from `data/sample/`.
- Never inspects, processes, or logs real company confidential documents.
- Operates locally on CPU without external network or cloud dependencies.
- Enforces strict grounded citations and fails safely to HR Help Desk on unanswerable queries.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from src.generation import (
    BaseLLMClient,
    MockLLMClient,
    PolicyAnswer,
    PolicyAnswerGenerator,
    PolicyPromptBuilder,
    RetrievedContextChunk,
    STANDARD_REFUSAL_MESSAGE,
)
from src.ingestion.document_register import DocumentRegister
from src.ingestion.pipeline import DocumentIngestionPipeline
from src.retrieval.pipeline import PolicyRetrieverPipeline
from src.retrieval.query_understanding import QueryNormalizer, NormalizedQuery


def _load_document_register(path_or_obj: Optional[Union[DocumentRegister, str, Path]]) -> DocumentRegister:
    """Helper to safely resolve or load a DocumentRegister."""
    if isinstance(path_or_obj, DocumentRegister):
        return path_or_obj
    if isinstance(path_or_obj, (str, Path)):
        p = Path(path_or_obj)
        if p.is_file():
            if p.suffix.lower() == ".csv":
                return DocumentRegister.load_csv(p)
            return DocumentRegister.load_json(p)
        return DocumentRegister()

    # Default fallback to synthetic_document_register.json if present
    default_reg_path = Path("data/sample/synthetic_document_register.json")
    if default_reg_path.is_file():
        return DocumentRegister.load_json(default_reg_path)
    return DocumentRegister()


class EnterprisePolicyCopilot:
    """Unified coordinator for the Enterprise Policy Copilot RAG system."""

    def __init__(
        self,
        register: Optional[Union[DocumentRegister, str, Path]] = None,
        as_of_date: Optional[Union[str, datetime.date]] = None,
        ingestion_pipeline: Optional[DocumentIngestionPipeline] = None,
        retriever_pipeline: Optional[PolicyRetrieverPipeline] = None,
        answer_generator: Optional[PolicyAnswerGenerator] = None,
        embedding_model: Optional[Any] = None,
        embedding_model_name: str = "sentence-transformers/all-mpnet-base-v2",
        llm_client: Optional[BaseLLMClient] = None,
        refusal_message: str = STANDARD_REFUSAL_MESSAGE,
        chunk_strategy: str = "section_aware",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        enable_reranking: bool = False,
    ) -> None:
        """Initialize EnterprisePolicyCopilot.

        Args:
            register: DocumentRegister instance, path to register JSON/CSV, or None to auto-detect.
            as_of_date: Policy evaluation date ('YYYY-MM-DD' or date object). Default None (uses register dates).
            ingestion_pipeline: Optional pre-configured DocumentIngestionPipeline.
            retriever_pipeline: Optional pre-configured PolicyRetrieverPipeline.
            answer_generator: Optional pre-configured PolicyAnswerGenerator.
            embedding_model: Pre-loaded embedding model instance (e.g. SentenceTransformer or mock).
            embedding_model_name: Model identifier if embedding_model is not pre-loaded.
            llm_client: Pluggable LLM client adapter (defaults to MockLLMClient).
            refusal_message: Fallback refusal message directing employees to HR Help Desk.
            chunk_strategy: Chunking strategy for retrieval indexing ('section_aware', 'fixed_size', 'sentence_window').
            chunk_size: Chunk size in characters for fixed_size and section_aware.
            chunk_overlap: Chunk overlap in characters.
            enable_reranking: Whether to apply second-stage Cross-Encoder re-ranking.
        """
        # 1. Resolve Document Register
        self.register: DocumentRegister = _load_document_register(register)

        self.as_of_date = as_of_date
        self.refusal_message = refusal_message

        # 2. Document Ingestion Pipeline
        self.ingestion: DocumentIngestionPipeline = ingestion_pipeline or DocumentIngestionPipeline(
            register=self.register,
            as_of_date=self.as_of_date,
        )

        # 3. Policy Retriever Pipeline
        self.retriever: PolicyRetrieverPipeline = retriever_pipeline or PolicyRetrieverPipeline(
            embedding_model=embedding_model,
            embedding_model_name=embedding_model_name,
            chunk_strategy=chunk_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            enable_reranking=enable_reranking,
        )

        # 4. Answer Generator
        self.generator: PolicyAnswerGenerator = answer_generator or PolicyAnswerGenerator(
            llm_client=llm_client,
            refusal_message=self.refusal_message,
        )

        # 5. Query Understanding & Normalization (Tanglish, typo, and informal query support)
        self.query_normalizer = QueryNormalizer()

        # State tracking
        self._is_ready: bool = False
        self._indexed_sections: List[Dict[str, Any]] = []

    @property
    def is_ready(self) -> bool:
        """Return True if documents or sections have been indexed and pipeline is query-ready."""
        return self._is_ready and self.retriever.is_indexed

    @property
    def total_indexed_chunks(self) -> int:
        """Return total number of text chunks currently indexed in retrieval store."""
        return len(self.retriever.chunks) if self.retriever and self.retriever.chunks else 0

    @property
    def indexed_sections_count(self) -> int:
        """Return total number of raw policy sections ingested."""
        return len(self._indexed_sections)

    @property
    def version_summary(self) -> Dict[str, Any]:
        """Return summary of tracked policy versions and deduplication metrics."""
        vm = getattr(self.ingestion, "last_version_manager", None)
        if vm is not None:
            summary = vm.get_summary()
            return {
                "active_policies_count": summary["active_current_versions"],
                "total_documents_tracked": summary["total_documents_scanned"],
                "duplicate_files_count": summary["duplicate_files_detected"],
                "superseded_versions_count": summary["superseded_versions_excluded"],
                "future_versions_count": summary["future_effective_excluded"],
                "inactive_policies_count": summary["inactive_archived_excluded"],
                "as_of_date": summary["as_of_date"],
                "details": summary,
            }
        return {
            "active_policies_count": len(set(s.get("doc_id", "") for s in self._indexed_sections if s.get("doc_id"))),
            "total_documents_tracked": len(self._indexed_sections),
            "duplicate_files_count": 0,
            "superseded_versions_count": 0,
            "future_versions_count": 0,
            "inactive_policies_count": 0,
            "as_of_date": str(self.as_of_date) if self.as_of_date else None,
        }

    def load_and_index_documents(
        self,
        documents_dir: Union[str, Path] = "data/sample/fixtures",
        filter_active_versions: bool = True,
        as_of_date: Optional[Union[str, datetime.date]] = None,
        recursive: bool = True,
        supported_types: Optional[Sequence[str]] = None,
        include_superseded: bool = False,
        **kwargs: Any,
    ) -> int:
        """Ingest all supported documents from a directory, resolve versions, and build retrieval index.

        Args:
            documents_dir: Path to directory containing policy documents.
            filter_active_versions: Whether to apply version manager deduplication and active version selection.
            as_of_date: Optional evaluation date override ('YYYY-MM-DD').
            recursive: Whether to scan subdirectories.
            supported_types: Specific file types to ingest (e.g. ('pdf', 'docx', 'html', 'xlsx')).
            include_superseded: Whether to index superseded policies with provenance flag.
            **kwargs: Extra parser keyword arguments.

        Returns:
            Total number of chunks produced and indexed.

        Raises:
            NotADirectoryError: If documents_dir does not exist or is not a directory.
            ValueError: If no valid policy sections could be extracted.
        """
        dir_path = Path(documents_dir)
        if not dir_path.is_dir():
            raise NotADirectoryError(f"Documents directory not found: {documents_dir}")

        eval_date = as_of_date or self.as_of_date
        if eval_date is not None:
            self.as_of_date = eval_date
            self.ingestion.as_of_date = eval_date

        # Ingest documents through ingestion pipeline
        sections = self.ingestion.ingest_directory(
            directory_path=dir_path,
            recursive=recursive,
            supported_types=supported_types,
            filter_active_versions=filter_active_versions,
            register=self.register,
            as_of_date=eval_date,
            include_superseded=include_superseded,
            **kwargs,
        )

        if not sections:
            raise ValueError(f"No valid policy sections extracted from directory: {documents_dir}")

        return self.load_and_index_sections(sections)

    def load_and_index_sections(self, policy_sections: Sequence[Dict[str, Any]]) -> int:
        """Build retrieval index directly from pre-parsed policy section dictionaries.

        Args:
            policy_sections: Sequence of section dictionaries containing doc_id, document_title,
                             section_heading, section_content, version, effective_date.

        Returns:
            Total number of chunks produced and indexed.

        Raises:
            ValueError: If policy_sections is empty or malformed.
        """
        if not isinstance(policy_sections, (list, tuple)) or len(policy_sections) == 0:
            raise ValueError("policy_sections must be a non-empty list or tuple.")

        total_chunks = self.retriever.build_index(policy_sections)
        self._indexed_sections = list(policy_sections)
        self._is_ready = True
        return total_chunks

    def sync_to_supabase(
        self,
        store: Optional[Any] = None,
        batch_size: int = 50,
    ) -> int:
        """Sync currently indexed synthetic policy chunks to Supabase vector storage.

        Optional bridge that pushes the pipeline's active chunk set to public.policy_chunks
        using deterministic UUIDv5 primary keys and precomputed embeddings (if available)
        or reuses the copilot's embedding model.

        Args:
            store: Optional SupabasePolicyStore instance. If None, instantiates a default store.
            batch_size: Batch size for database upsert calls.

        Returns:
            Total count of policy chunk records stored in Supabase.

        Raises:
            RuntimeError: If called before indexing documents or sections.
        """
        if not self.is_ready or not self.retriever.chunks:
            raise RuntimeError(
                "No indexed policy chunks to sync. Please call load_and_index_documents() "
                "or load_and_index_sections() before syncing to Supabase."
            )

        if store is None:
            from src.storage.supabase_policy_store import SupabasePolicyStore
            store = SupabasePolicyStore(embedding_model=self.retriever.embedding_model)

        # Reuse precomputed embeddings from FAISS vector store if dimension is 768
        precomputed_embeddings = None
        vs = self.retriever.vector_store
        if vs is not None and getattr(vs, "dimension", None) == 768:
            try:
                if hasattr(vs.index, "reconstruct_n"):
                    precomputed_embeddings = vs.index.reconstruct_n(0, vs.total_vectors)
            except Exception:
                precomputed_embeddings = None

        return store.store_chunks(
            chunks=self.retriever.chunks,
            embeddings=precomputed_embeddings,
            batch_size=batch_size,
        )

    def ask(self, question: str, top_k: int = 5) -> PolicyAnswer:
        """Answer an employee policy question using end-to-end retrieval and grounded generation.

        Execution Flow:
        1. Pre-condition Check: Ensures corpus has been indexed.
        2. Query Retrieval: Performs hybrid retrieval (dense FAISS + sparse BM25 with RRF).
        3. Safety Guardrails & Synthesis: Evaluates input query, validates evidence relevance,
           generates cited answer or safe HR Help Desk refusal, and checks output grounding.

        Args:
            question: Employee search query or natural language policy question.
            top_k: Number of retrieved context chunks to retrieve for synthesis (default 5).

        Returns:
            Structured PolicyAnswer containing:
            - question: Original query
            - answer: Synthesized answer text or safe refusal
            - citations: List of source documents, sections, versions, and effective dates
            - status: 'answered', 'refused_insufficient_evidence', or 'refused_guardrail_violation'
            - is_refusal: True if query was safely refused
            - refusal_reason: Explanation if refused
            - guardrail_notes: List of triggered guardrail observations
            - provenance: Evaluation context and retrieved chunk count

        Raises:
            RuntimeError: If called before indexing documents or sections.
        """
        if not self.is_ready:
            raise RuntimeError(
                "EnterprisePolicyCopilot pipeline is not ready. Call load_and_index_documents() "
                "or load_and_index_sections() before asking questions."
            )

        # 1. Normalize Query (handling Tanglish, typos, and informal phrasing)
        norm_result = self.query_normalizer.normalize(question)
        search_query = norm_result.normalized_query

        # 2. Retrieve Candidate Evidence Chunks using normalized query
        retrieved_chunks = self.retriever.search(query=search_query, top_k=top_k)

        # Multi-clause and domain query supplementation
        seen_ids = {c.get("chunk_id") for c in retrieved_chunks}
        queries_to_supplement = []
        if norm_result.has_corrections and question != search_query:
            queries_to_supplement.append(question)
        if norm_result.expanded_keywords:
            queries_to_supplement.append(" ".join(norm_result.expanded_keywords))

        # Sub-clause breakdown for multi-part queries (e.g. "dinner limits AND when must claims be submitted")
        sub_clauses = re.split(r"\b(?:and|as well as|also|along with)\b|[;?]", search_query, flags=re.IGNORECASE)
        for clause in sub_clauses:
            clean_c = clause.strip()
            if len(clean_c.split()) >= 3 and clean_c.lower() != search_query.lower():
                queries_to_supplement.append(clean_c)

        for sup_q in queries_to_supplement:
            extra_chunks = self.retriever.search(query=sup_q, top_k=top_k)
            for ec in extra_chunks:
                if ec.get("chunk_id") not in seen_ids:
                    retrieved_chunks.append(ec)
                    seen_ids.add(ec.get("chunk_id"))

        # 3. Grounded Answer Generation with Guardrails
        eval_date = str(self.as_of_date) if self.as_of_date is not None else None
        return self.generator.generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
            as_of_date=eval_date,
            normalized_question=search_query if norm_result.has_corrections else None,
            normalization_metadata={
                "is_tanglish": norm_result.is_tanglish,
                "has_typos": norm_result.has_typos,
                "detected_intent": norm_result.detected_intent,
                "normalized_query": norm_result.normalized_query,
            },
        )
