# Enterprise Policy Copilot — Retrieval Module Technical Handoff

This document serves as the comprehensive technical handoff for the **Chunking, Embeddings, and Retrieval** module of the Enterprise Policy Copilot RAG project. It documents the implemented components, exact input/output data contracts, public class/function APIs, recommended cross-module integration interfaces, limitations, and testing procedures.

---

## 1. Module Overview & Role in RAG Pipeline

In the enterprise RAG architecture, the retrieval module bridges the gap between **Document Ingestion** (parsing, OCR, and section extraction) and **Response Generation** (LLM synthesis and citation attribution).

```
+--------------------------+
| Document Ingestion       |
| (Parsing / Structure)    |
+------------+-------------+
             |
             | Section Records (JSON/Dict)
             v
+--------------------------+
| Chunking & Indexing      |
| (Stages 2-6)             |
| - Text Segmentation      |
| - Dense FAISS Indexing   |
| - Sparse BM25 Indexing   |
+------------+-------------+
             |
             | Query String
             v
+--------------------------+
| Two-Stage Retrieval      |
| (Stages 6-7)             |
| 1. Hybrid RRF Search     |
| 2. Cross-Encoder Rerank  |
+------------+-------------+
             |
             | Ranked Relevant Chunks with Metadata
             v
+--------------------------+
| LLM Synthesis Module     |
| (Context & Citations)    |
+--------------------------+
```

### Core Responsibilities:
1. **Granular Segmentation**: Divide incoming policy section texts into manageable, context-preserving text chunks using configurable chunking strategies without losing clause boundaries or mixing documents.
2. **Dual-Representation Indexing**:
   - **Dense Vectors**: Semantic embeddings generated locally via Sentence Transformers and indexed in FAISS (`IndexFlatIP`).
   - **Sparse Lexical**: Inverted keyword index using BM25 (`rank-bm25`).
3. **Hybrid Search & Fusion**: Combine dense semantic candidates with sparse lexical candidates via Reciprocal Rank Fusion (RRF) to eliminate scale calibration issues and balance keyword precision with semantic recall.
4. **Second-Stage Re-ranking**: Score top candidates jointly with query text using a Cross-Encoder for deep attention-based relevance filtering before LLM ingestion.
5. **Evaluation Framework**: Programmatically measure retrieval performance using standard IR metrics: Recall@k, Mean Reciprocal Rank (MRR), Hit@k, and Precision@k.

---

## 2. Implemented Components

The module is organized under `src/retrieval/` across seven cohesive Python submodules:

| Component | Source File | Key Responsibilities |
|---|---|---|
| **Chunking Engine** | [`src/retrieval/chunking.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/src/retrieval/chunking.py) | Fixed-size character slicing, section-aware hierarchical segmentation (paragraphs $\rightarrow$ sentences $\rightarrow$ words), sentence-window grouping, deterministic chunk ID generation, and character offset tracking. |
| **Dense Embeddings** | [`src/retrieval/embeddings.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/src/retrieval/embeddings.py) | Local model loading (`all-MiniLM-L6-v2`, `all-mpnet-base-v2`), programmatic dimension detection, L2 vector normalization for cosine similarity, NaN/Inf validation, and metadata-preserving chunk batch embedding. |
| **Vector Store (FAISS)** | [`src/retrieval/vector_store.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/src/retrieval/vector_store.py) | Local CPU FAISS vector management using `IndexFlatIP`, explicit 1-to-1 mapping between vector row IDs and chunk metadata, top-$k$ search, and binary (`.faiss`) + metadata sidecar (`.json`) serialization. |
| **BM25 Keyword Retriever** | [`src/retrieval/bm25_retriever.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/src/retrieval/bm25_retriever.py) | In-memory BM25 Okapi lexical retrieval (`rank-bm25`), alphanumeric tokenization with punctuation stripping, empty query safeguards, and deterministic score sorting. |
| **Hybrid Retriever & RRF** | [`src/retrieval/hybrid_retriever.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/src/retrieval/hybrid_retriever.py) | Candidate fusion using Reciprocal Rank Fusion ($k=60$), joining dense and BM25 candidate lists by stable `chunk_id`, preserving component ranks/scores, and outputting unified rankings. |
| **Cross-Encoder Re-ranker** | [`src/retrieval/reranker.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/src/retrieval/reranker.py) | Second-stage pair scoring (`query`, `chunk_text`), local Hugging Face cache verification (`is_model_cached`), download safety checks (`allow_download=False`), and score assignment. |
| **Retrieval Evaluation** | [`src/retrieval/evaluation.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/src/retrieval/evaluation.py) | Quantitative metrics: Recall@k, MRR, Hit@k, Precision@k, unanswerable handling, per-question breakdown, and multi-question dataset evaluation. |

---

## 3. Input Data Format (Document Ingestion Contract)

The chunking and indexing functions expect policy sections structured as dictionaries.

### Required Fields for Section Records:
- `doc_id` (`str`): Unique identifier for the parent document (e.g. `"POL-AL-001"`).
- `document_title` (`str`): Human-readable document name (e.g. `"Annual Leave Policy"`).
- `section_heading` (`str`): Title of the specific section (e.g. `"Leave Entitlement"`).
- `section_content` (`str`): The raw text body of the section to be chunked.

### Optional Context Fields (Preserved in Chunk Metadata):
- `version` (`str`): Document version string (e.g. `"1.0"`).
- `effective_date` (`str`): Effective date (e.g. `"2025-01-01"`).
- Any custom enterprise metadata (e.g., department, category, jurisdiction).

### Synthetic Ingestion Input Example:
```json
{
  "doc_id": "POL-AL-001",
  "document_title": "Annual Leave Policy",
  "section_heading": "Leave Entitlement",
  "section_content": "Eligible full-time employees are entitled to 18 working days of paid annual leave per calendar year. Part-time employees receive a prorated entitlement based on their contracted hours relative to a standard 40-hour work week. Unused annual leave up to a maximum of 5 days may be carried forward to the following calendar year, but carried-forward days must be used before March 31. Any unused carried-forward leave that is not used by this deadline will lapse automatically.",
  "version": "1.0",
  "effective_date": "2025-01-01"
}
```

---

## 4. Output Data Format (LLM Generation Contract)

When a retrieval query is executed through the retrieval pipeline, the returned candidate list contains dictionaries structured as follows:

### A. Stage 6 Hybrid Retrieval Output Structure:
```python
{
    "rank": 1,                                    # Final 1-based integer rank
    "chunk_id": "POL-AL-001_leave_entitlement_chk00", # Stable deterministic chunk ID
    "rrf_score": 0.032787,                       # Composite Reciprocal Rank Fusion score
    "dense_rank": 1,                             # Rank in FAISS dense retriever (or None)
    "dense_score": 0.8415,                       # Cosine similarity score from dense search (or None)
    "bm25_rank": 1,                              # Rank in BM25 lexical retriever (or None)
    "bm25_score": 7.4210,                        # Raw BM25 score (or None)
    "metadata": {                                # Full inherited document metadata
        "doc_id": "POL-AL-001",
        "document_title": "Annual Leave Policy",
        "section_heading": "Leave Entitlement",
        "chunk_index": 0,
        "chunk_text": "Eligible full-time employees are entitled to 18 working days of paid annual leave...",
        "char_length": 456,
        "word_count": 68,
        "start_char": 0,
        "end_char": 456,
        "version": "1.0",
        "effective_date": "2025-01-01"
    }
}
```

### B. Stage 7 Re-ranked Output Structure:
When passed through `CrossEncoderReranker.rerank()`, the dictionary retains all Stage 6 fields and appends re-ranking telemetry:
```python
{
    "rerank_rank": 1,                            # 1-based rank after Cross-Encoder re-ranking
    "rerank_score": 4.8000,                      # Cross-Encoder relevance score
    "rank": 1,                                   # Original Stage 6 RRF rank
    "chunk_id": "POL-AL-001_leave_entitlement_chk00",
    "rrf_score": 0.032787,
    "dense_rank": 1,
    "dense_score": 0.8415,
    "bm25_rank": 1,
    "bm25_score": 7.4210,
    "metadata": { ... }
}
```

---

## 5. Public Function & Class Reference

All public APIs are exported directly from `src.retrieval`:

### 1. Chunking Functions (`src/retrieval/chunking.py`)

- `fixed_size_chunk(text, chunk_size=500, chunk_overlap=100, metadata=None) -> List[Dict[str, Any]]`
  Splits text into fixed character windows with sliding overlap.

- `section_aware_chunk(text, chunk_size=500, chunk_overlap=100, metadata=None) -> List[Dict[str, Any]]`
  Splits text respecting structural boundaries: paragraphs $\rightarrow$ sentences $\rightarrow$ word fallback.

- `sentence_window_chunk(text, window_size=3, step_size=1, metadata=None) -> List[Dict[str, Any]]`
  Segments text into sentences and groups consecutive sentences into overlapping windows.

- `chunk_policy_dataset(dataset, chunk_size=500, chunk_overlap=100) -> List[Dict[str, Any]]`
  Batch-processes a list of section records using fixed-size chunking.

- `chunk_policy_dataset_section_aware(dataset, chunk_size=500, chunk_overlap=100) -> List[Dict[str, Any]]`
  Batch-processes a list of section records using section-aware chunking.

- `chunk_policy_dataset_sentence_window(dataset, window_size=3, step_size=1) -> List[Dict[str, Any]]`
  Batch-processes a list of section records using sentence-window chunking.

### 2. Embeddings & Vector Store (`src/retrieval/embeddings.py`, `src/retrieval/vector_store.py`)

- `load_embedding_model(model_name="sentence-transformers/all-MiniLM-L6-v2", device=None) -> Any`
  Loads a SentenceTransformer model locally.

- `get_embedding_dimension(model) -> int`
  Programmatically reads output dimension (384 for MiniLM, 768 for MPNet).

- `embed_chunks(chunks, model, text_key="chunk_text", batch_size=32, normalize=True) -> Dict[str, Any]`
  Generates L2-normalized float32 NumPy embedding matrix for chunk dictionaries while preserving metadata.

- `FAISSVectorStore(dimension: int, index_type: str = "FlatIP")`
  Class managing a local FAISS `IndexFlatIP` index with explicit metadata mapping:
  - `.add_vectors(embeddings, metadata=None, chunk_ids=None, normalize=False) -> int`
  - `.search(query_vector, k=5, normalize_query=True) -> List[Dict[str, Any]]`
  - `.save(directory, prefix="index") -> Tuple[str, str]` (saves `.faiss` and `_metadata.json`)
  - `FAISSVectorStore.load(directory, prefix="index") -> FAISSVectorStore`

### 3. BM25 & Hybrid Retrieval (`src/retrieval/bm25_retriever.py`, `src/retrieval/hybrid_retriever.py`)

- `BM25Retriever(chunks=None, text_key="chunk_text", k1=1.5, b=0.75)`
  Lexical keyword search over chunk records:
  - `.index_chunks(chunks: Sequence[Dict[str, Any]]) -> int`
  - `.search(query: str, top_k: int = 5) -> List[Dict[str, Any]]`

- `reciprocal_rank_fusion(ranked_lists, retriever_names=None, k=60, top_k=5) -> List[Dict[str, Any]]`
  Fuses multiple ranked lists using the RRF formula: $\sum \frac{1}{k + \text{rank}}$.

- `HybridRetriever(vector_store, bm25_retriever, embedding_model, rrf_k=60)`
  High-level hybrid retriever combining dense vector search and BM25:
  - `.search(query: str, top_k: int = 5, candidate_k: int = 20) -> List[Dict[str, Any]]`

### 4. Cross-Encoder Re-ranker (`src/retrieval/reranker.py`)

- `is_model_cached(model_name: str) -> bool`
  Inspects the local Hugging Face hub cache to confirm weights are present on disk.

- `CrossEncoderReranker(model=None, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", batch_size=16, allow_download=False)`
  Deep cross-attention scoring over candidate chunks:
  - `.rerank(query: str, candidates: Sequence[Dict[str, Any]], top_k=None, text_key="chunk_text") -> List[Dict[str, Any]]`

### 5. Evaluation Framework (`src/retrieval/evaluation.py`)

- `compute_recall_at_k(retrieved_ids, relevant_ids, k=5) -> float`
- `compute_reciprocal_rank(retrieved_ids, relevant_ids, max_k=None) -> float`
- `compute_hit_at_k(retrieved_ids, relevant_ids, k=5) -> int`
- `compute_precision_at_k(retrieved_ids, relevant_ids, k=5) -> float`
- `evaluate_dataset(eval_items, k=5) -> Dict[str, Any]`

---

## 6. Integration Guide

### How Document Ingestion Connects to Retrieval:
1. Ingestion parses source documents (e.g. PDFs, Word docs) into structured section dictionaries containing `doc_id`, `document_title`, `section_heading`, and `section_content`.
2. Ingestion passes the section list to `chunk_policy_dataset_section_aware(sections)` (recommended strategy).
3. The resulting chunk list is passed to `embed_chunks()` and `BM25Retriever.index_chunks()`.
4. FAISS vectors and metadata are persisted locally via `store.save(storage_dir)`.

### How Retrieval Connects to the LLM Generation Module:
1. When a user asks a question, the LLM module calls `hybrid_retriever.search(query, top_k=5)`.
2. The LLM module receives the ranked list of chunk dictionaries.
3. For prompt generation, the LLM module formats the context window using the `metadata["chunk_text"]`, citing `document_title` and `section_heading`.

```python
# LLM Context Formatting Pattern
context_blocks = []
for result in retrieved_results:
    meta = result["metadata"]
    context_blocks.append(
        f"[{meta['doc_id']}: {meta['document_title']} - {meta['section_heading']}]\n"
        f"{meta['chunk_text']}"
    )
context_prompt = "\n\n---\n\n".join(context_blocks)
```

---

## 7. Unified Integration Interface (`src/retrieval/pipeline.py`)

To simplify interactions across teams, we have implemented a production-ready facade class, `PolicyRetrieverPipeline`, that unifies document ingestion, chunking, dense vector indexing, sparse BM25 indexing, hybrid RRF search, and optional cross-encoder re-ranking into a simple two-method contract:

> **[STATUS: FULLY IMPLEMENTED & VERIFIED]**
> *Implemented in `src/retrieval/pipeline.py` and exported directly from `src.retrieval`. Validated by 13 unit and end-to-end integration tests in `tests/test_pipeline.py`.*

### Class Definition & API

```python
from src.retrieval import PolicyRetrieverPipeline

pipeline = PolicyRetrieverPipeline(
    embedding_model=None,  # Or pre-loaded model / mock
    embedding_model_name="sentence-transformers/all-mpnet-base-v2",
    chunk_strategy="section_aware",  # 'section_aware' (recommended), 'fixed_size', or 'sentence_window'
    chunk_size=500,
    chunk_overlap=100,
    rrf_k=60,
    enable_reranking=False,  # Set True when cross-encoder weights are approved
)

# 1. Ingestion Phase: Chunk and Index raw policy sections
num_chunks = pipeline.build_index(policy_sections)

# 2. Retrieval Phase: Retrieve top-k ranked context chunks for LLM Generation
results = pipeline.search(query="How many days can be carried forward?", top_k=5)

# Optional: Persist FAISS index & metadata sidecar
pipeline.save_index(directory="data/vector_store/synthetic", prefix="policy_index")
```

### Methods Summary:

1. **`__init__(...)`**: Configures embedding model, chunking parameters, RRF constant, and optional re-ranker.
2. **`build_index(policy_sections: Sequence[Dict[str, Any]]) -> int`**:
   - Ingests parsed section records from Document Ingestion.
   - Executes the selected chunking strategy (`section_aware`, `fixed_size`, or `sentence_window`).
   - Generates L2-normalized dense embeddings via FAISS `IndexFlatIP`.
   - Builds sparse BM25 index over chunk tokens.
   - Instantiates `HybridRetriever`.
   - Returns the total count of indexed chunks.
3. **`search(query: str, top_k: int = 5, candidate_k: int = 20) -> List[Dict[str, Any]]`**:
   - Executes first-stage hybrid retrieval combining FAISS dense cosine similarity and BM25 lexical scores via Reciprocal Rank Fusion (RRF).
   - If `enable_reranking=True`, applies second-stage cross-encoder re-ranking.
   - Returns ranked chunk records with top-level convenience attributes (`chunk_text`, `doc_id`, `document_title`, `section_heading`), ranking metrics (`rrf_score`, `dense_rank`, `bm25_rank`), and full `metadata` dictionary.
4. **`save_index(directory: Union[str, Path], prefix: str = "pipeline_index") -> Tuple[str, str]`**:
   - Serializes the FAISS binary vector index and JSON metadata sidecar to disk.

---

## 8. Current Limitations & Pending Work

1. **Synthetic Evaluation Only**:
   - All evaluation benchmarks and metrics (Recall@5, MRR, Hit@5) were computed on the 18-question synthetic dataset (`data/sample/synthetic_eval_questions.json`).
   - Official evaluation on the client development dataset (`eval_questions_dev.csv`) remains pending approval.
2. **Cross-Encoder Model Weights Not Downloaded**:
   - In accordance with Security Rule 8, `cross-encoder/ms-marco-MiniLM-L-6-v2` has not been downloaded from Hugging Face Hub.
   - The `CrossEncoderReranker` class is fully implemented and tested using deterministic mocks, but live transformer re-ranking requires downloading ~80 MB of model weights.
3. **Storage of Real Policy Data Pending**:
   - The pipeline currently stores synthetic vectors under `data/vector_store/synthetic/`.
   - Ingestion of actual company policies into `data/raw/` and indexing into `data/vector_store/` requires official authorization.
4. **End-to-End Module Integration**:
   - Ingestion and LLM modules are being developed in parallel branches; integration testing with live LLM synthesis will take place in the shared integration branch.

---

## 9. Testing & Quality Assurance

The retrieval module is covered by **131 automated unit and integration tests** using Python's standard `unittest` framework:

```powershell
# Run the complete test suite from the repository root
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

### Test Coverage Breakdown:
- [`tests/test_chunking.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/tests/test_chunking.py): 45 tests (fixed-size, section-aware, sentence-window, edge cases, offsets).
- [`tests/test_embeddings.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/tests/test_embeddings.py): 14 tests (dimensions, normalization, NaN/Inf checks, metadata).
- [`tests/test_vector_store.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/tests/test_vector_store.py): 13 tests (FAISS IndexFlatIP, mapping, save/load, empty checks).
- [`tests/test_bm25_retriever.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/tests/test_bm25_retriever.py): 11 tests (tokenization, ranking, top-k, empty queries, tie-breaking).
- [`tests/test_hybrid_retriever.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/tests/test_hybrid_retriever.py): 9 tests (RRF math formula, candidate fusion, metadata, unmatched ranks).
- [`tests/test_reranker.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/tests/test_reranker.py): 11 tests (pair construction, re-rank scores, safety checks against downloads).
- [`tests/test_pipeline.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/tests/test_pipeline.py): 13 tests (pipeline initialization, build_index, hybrid search, re-ranking, save_index, end-to-end integration).
- [`tests/test_evaluation.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/tests/test_evaluation.py): 15 tests (Recall@k, MRR, Hit@k, Precision@k, unanswerable handling).
