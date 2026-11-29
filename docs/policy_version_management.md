# Policy Version Management and Duplicate Detection

**Enterprise Policy Copilot — Document Ingestion Subsystem**
**Module**: `src/ingestion/version_manager.py` | `src/ingestion/document_register.py`

---

## 1. Overview & Objectives

In enterprise policy environments, policies evolve continuously over time. When employees query an enterprise copilot, the system must **strictly retrieve the currently active and legally effective policy rules**, preventing obsolete, superseded, or not-yet-effective future revisions from polluting the retrieval index.

This document describes the design, rules, and mathematical determinism governing:
1. **Cryptographic Content Hashing & Duplicate File Detection**
2. **Metadata Reconciliation with the Document Register**
3. **Multi-Version Identification and Active Version Selection**
4. **Exclusion of Superseded and Future-Dated Documents from RAG Indexing**
5. **End-to-End Provenance Preservation**

---

## 2. Core Architecture

```
[ Incoming Policy Files ] (.pdf, .docx, .html, .xlsx)
          │
          ▼
┌───────────────────────────────────────────────┐
│       1. Cryptographic Content Hashing         │
│  - Compute SHA-256 over raw binary bytes       │
│  - Detect exact duplicates; map to canonical   │
└───────────────────────────────────────────────┘
          │ (Unique Files Only)
          ▼
┌───────────────────────────────────────────────┐
│       2. Document Register Reconciliation     │
│  - Match by file_name or doc_id               │
│  - Attach: doc_id, title, owner, version,      │
│            effective_from, status             │
└───────────────────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────┐
│       3. Active Version Selection Engine      │
│  - Evaluate against as_of_date                │
│  - Filter status == 'active'                  │
│  - Filter effective_from <= as_of_date        │
│  - Sort: (effective_from DESC, version DESC)  │
│  - Designate 1 Active Version per doc_id      │
└───────────────────────────────────────────────┘
          │
          ├───► Superseded / Inactive / Future (Excluded from Index)
          │
          ▼ (Active Version Sections Only)
┌───────────────────────────────────────────────┐
│     4. Enriched Policy Section Provenance     │
│  - doc_id, document_title, section_heading,   │
│    section_content, version, effective_date   │
│  - owner, content_hash, is_active_version=True│
└───────────────────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────┐
│     PolicyRetrieverPipeline.build_index()     │
│  - Section-Aware Chunking                     │
│  - FAISS Vector Store + BM25 Lexical Index    │
└───────────────────────────────────────────────┘
```

---

## 3. Cryptographic Duplicate Detection

- **Algorithm**: `SHA-256` computed over 64 KB streaming binary chunks.
- **Deduplication Logic**:
  - The first encountered file for a given hash is designated the canonical file (`_seen_hashes[hash] = path`).
  - Any subsequent file exhibiting the exact same hash is marked `is_duplicate = True` and records `duplicate_of = canonical_path`.
  - Duplicate files are automatically skipped during section extraction and never indexed into FAISS or BM25, preventing redundant index bloat and duplicate retrieval results.

---

## 4. Version Selection Rules & Assumptions

Given an evaluation date $T_{\text{as\_of}}$ (defaults to `datetime.date.today()`):

### Step 1: Candidate Eligibility Filter
For all documents belonging to a unique `doc_id`, a candidate version $D$ is eligible for selection if and only if:
1. $D$ is not an exact file duplicate (`is_duplicate == False`).
2. $D$ has active status:
   $$\text{status}(D) \in \{\text{'active'}, \text{'current'}\}$$
   Documents with status `'inactive'`, `'archived'`, `'superseded'`, `'draft'`, or `'deprecated'` are disqualified immediately.
3. $D$ is currently effective:
   $$T_{\text{effective}}(D) \le T_{\text{as\_of}}$$
   **Future-Effective Rule**: Any document where $T_{\text{effective}}(D) > T_{\text{as\_of}}$ is classified as `future_effective` and rejected from the current retrieval index.

### Step 2: Deterministic Ranking & Winner Selection
Among all eligible candidate versions for a given `doc_id`, the candidates are ordered using the composite tuple:
$$\text{SortKey}(D) = \Big( T_{\text{effective}}(D), \;\; \text{parse\_version}(\text{version}(D)), \;\; \text{source\_path}(D) \Big)$$

- **Primary Criterion — Effective Date**: The candidate with the most recent past or present effective date takes precedence.
- **Secondary Criterion — Version Tuple**: If two revisions share the same effective date, the semantic version tuple $(v_{\text{major}}, v_{\text{minor}}, v_{\text{patch}})$ determines the winner (e.g. `(2, 1)` > `(2, 0)`).
- **Tertiary Criterion — Deterministic Path**: Path string tiebreaker ensures 100% deterministic reproducibility across platforms.

### Step 3: State Assignment
- **Winner**: Marked `is_active_version = True`.
- **Remaining Candidates**:
  - If rejected due to future date $\to$ labeled `resolution_note = "Future effective date exceeds as_of_date"`.
  - If eligible but superseded by a newer version $\to$ labeled `resolution_note = "Superseded by v{winner.version}"`.
  - If rejected due to status $\to$ labeled `resolution_note = "Non-active status"`.

---

## 5. RAG Retrieval Safety & Prevention of Superseded Content

When building the retrieval index:

```python
from src.ingestion import DocumentIngestionPipeline, DocumentRegister
from src.retrieval import PolicyRetrieverPipeline

register = DocumentRegister.load_json("data/sample/synthetic_document_register.json")
ingestion = DocumentIngestionPipeline(register=register, as_of_date="2025-06-01")

# Ingest directory with active version filtering enabled
indexable_sections = ingestion.ingest_directory(
    directory_path="data/sample/fixtures/versions",
    filter_active_versions=True,  # Excludes superseded, inactive, and future-dated policies
)

# Hand off directly to PolicyRetrieverPipeline
retriever = PolicyRetrieverPipeline()
retriever.build_index(indexable_sections)
```

### Safety Guarantees:
1. **Zero Obsolete Rules in Index**: A search for policy rules (e.g. *"annual leave entitlement"*) will match only the 25-day allowance from v2.0, never the obsolete 20-day rule from v1.0.
2. **Zero Premature Rules**: Future revisions (e.g. v3.0 effective in 2027) cannot be leaked to employees before their legal activation date.
3. **Full Provenance Transparency**: Every retrieved context chunk injected into the LLM contains:
   - `doc_id`: e.g. `"POL-AL-001"`
   - `document_title`: e.g. `"Annual Leave Policy"`
   - `version`: e.g. `"2.0"`
   - `effective_date` / `effective_from`: e.g. `"2024-06-01"`
   - `owner`: e.g. `"HR Operations"`
   - `content_hash`: SHA-256 digest
   - `is_active_version`: `True`

---

## 6. Assumptions & Limitations

1. **Date Format**: Standard ISO 8601 (`YYYY-MM-DD`) is expected in the document register. Unparseable dates fall back to epoch (`1970-01-01`).
2. **Semantic Versioning**: Standard numeric or semantic versioning (`X.Y` or `X.Y.Z`) is parsed cleanly; alphanumeric tags (e.g. `alpha`, `rc1`) are stripped to numeric components.
3. **Time Zone**: Dates are evaluated as calendar dates without intraday timestamps.
