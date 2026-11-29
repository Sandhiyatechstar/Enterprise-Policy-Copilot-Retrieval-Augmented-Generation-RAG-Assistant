# Retrieval Benchmark Report: FAISS vs. Supabase pgvector vs. Hybrid BM25+RRF

**Project:** Enterprise Policy Copilot
**Document:** `docs/retrieval_benchmark_report.md`
**Date:** 2026-11-29
**Status:** Complete
**Security & Privacy:** 100% Synthetic Data Only (Zero confidential policies or employee logs accessed)

---

## 1. Executive Summary & Objective

The primary objective of this evaluation is to benchmark and compare candidate evidence retrieval across three distinct retrieval backends in the Enterprise Policy Copilot:
1. **Local FAISS Vector Retrieval:** In-memory dense similarity search using an exact Inner Product / Cosine flat index (`IndexFlatIP`).
2. **Supabase pgvector Vector Retrieval:** Managed PostgreSQL cloud vector similarity search using the `public.match_policy_chunks` stored procedure (PL/pgSQL RPC with `extensions.vector` cosine distance `<=>`).
3. **Hybrid Retrieval (BM25 + Dense FAISS with Reciprocal Rank Fusion):** Dual-channel sparse lexical and dense semantic indexing merged via rank-based reciprocal score fusion ($k=60$).

This report presents empirical retrieval accuracy metrics (Recall@5, MRR@5, Hit@5, Precision@5), latency statistics (mean, p50, p95 across repeated warm-up trials), ranking variations, label audit results, and limitations.

> **Evaluation Disambiguation:**
> The metrics in this report reflect **index candidate retrieval performance** executed via `tests/integration/compare_vector_retrieval.py`. They are measured at the candidate retrieval interface under identical pool sizes ($k=5$). These are strictly distinguished from the separate end-to-end evaluation harness (`EvaluationHarness`), which evaluates downstream answer generation, citation validity, and safety guardrails.

---

## 2. Evaluation Setup & Dataset Details

### 2.1 Benchmark Composition (`data/sample/synthetic_eval_benchmark.csv`)
The evaluation uses a curated 20-question synthetic benchmark representing enterprise policy inquiry scenarios:
* **Total Questions Processed:** 20
* **Usable Labeled Questions (Answerable):** 14 questions with verified ground-truth source documents, section headings, and verbatim text evidence.
* **Unanswerable Questions (Safety Controls):** 5 questions testing guardrails and out-of-scope refusals (`SYN-Q06`, `SYN-Q07`, `SYN-Q18`, `SYN-Q19`, `SYN-Q20`).
* **Unlabeled Questions (Excluded):** 1 question with unannotated ground-truth (`SYN-Q08`). Per project evaluation standards, missing labels are excluded from accuracy computations rather than penalized as failures.

### 2.2 Question Taxonomy
The 14 usable answerable questions cover varied query formulations:
* **Single-Fact Retrieval:** Direct inquiries targeting specific numeric caps or single clauses (`SYN-Q01`, `SYN-Q02`, `SYN-Q03`, `SYN-Q04`, `SYN-Q05`, `SYN-Q16`, `SYN-Q17`).
* **Informal Paraphrases:** Colloquial phrasings, casual employee language, and non-canonical terminology (`SYN-Q09`, `SYN-Q10`, `SYN-Q11`).
* **Version Conflicts:** Questions addressing superseded vs. active policy rules under `as_of_date="2025-06-01"` (`SYN-Q12`, `SYN-Q13`).
* **Multi-Hop / Multi-Section Queries:** Questions requiring distinct policy clauses or separate sections within a policy document (`SYN-Q14`, `SYN-Q15`).

### 2.3 Synthetic Document Corpus (`data/sample/fixtures`)
* **Total Active Indexed Chunks:** Exactly 15 chunks derived from active synthetic policy documents:
  * `POL-TE-002` (Travel and Expense Policy v1.5): 4 chunks
  * `POL-RW-001` (Remote Work Policy v2.0): 4 chunks
  * `POL-SB-003` (Compensation and Salary Bands v3.0): 2 chunks
  * `POL-SEC-004` (Information Security Policy v2.2): 3 chunks
  * `POL-AL-001` (Annual Leave Policy v2.0): 1 chunk
  * `DOC-SAMPLE_SCANN` (Scanned Policy Mock OCR v1.0): 1 chunk
* **Corpus Synchronization:** Both FAISS and Supabase pgvector were verified to contain the identical 15 active chunks before benchmark execution.

---

## 3. Embedding Model Specifications

* **Model Identifier:** `sentence-transformers/all-mpnet-base-v2`
* **Embedding Dimensionality:** 768 dimensions
* **Vector Normalization:** Unit L2-normalized ($||\mathbf{v}||_2 = 1.0$), ensuring inner product computation corresponds strictly to cosine similarity:
  $$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \mathbf{u} \cdot \mathbf{v}$$
* **Validation:** Both query vectors and stored chunk vectors are validated for exact 768-dimensional length and finite floating-point values ($\text{NaN}/\pm\infty$ rejected).

---

## 4. Evaluated Retrieval Methods

1. **FAISS Vector Retrieval (`PolicyRetrieverPipeline` / `FaissVectorStore`):**
   * Dense-only retrieval using local CPU FAISS `IndexFlatIP`.
   * Reconstructs candidate vectors and returns top-$k$ nearest neighbors ranked by inner product.
2. **Supabase pgvector RPC (`SupabasePolicyStore.search_similar`):**
   * Cloud vector similarity executed via PostgreSQL function `public.match_policy_chunks`.
   * Uses `extensions.vector(768)` and the cosine distance operator `<=>`, returning similarity scored as `1 - (chunk_embedding <=> query_embedding)`.
   * Server-side filtering enforces `filter_active_only` on the `status` column.
   * Execution role: `service_role` under `SECURITY INVOKER`.
3. **Hybrid Retrieval (`HybridPolicyRetriever`):**
   * Combines sparse BM25 scoring with dense FAISS vector search.
   * Merges results via Reciprocal Rank Fusion (RRF):
     $$\text{RRF\_Score}(d) = \sum_{m \in \{\text{BM25}, \text{Dense}\}} \frac{1}{60 + \text{Rank}_m(d)}$$

---

## 5. Comparative Evaluation Results

### 5.1 Retrieval Accuracy & Latency Metrics Table

All metrics were computed with cutoff $k=5$ across 100 latency measurement samples (5 repeated trials per query following a 2-cycle warm-up phase). Query embedding computation time is excluded from latency measurements to isolate index retrieval overhead.

> **Note on Latency Measurement & Run-to-Run Variability:**
> Latency measurements reflect **pure index retrieval overhead** across repeated test trials and **exclude query embedding generation time** ($\approx 15\text{–}25\text{ ms}$ on CPU for `all-mpnet-base-v2`). Latencies vary naturally between execution runs depending on local CPU scheduling, thread state, system cache warmth, and WAN network jitter to the cloud Supabase instance. These figures represent non-production experimental test results for relative architecture comparison, not production SLA commitments.

| Metric | Local FAISS Vector | Supabase pgvector RPC | Hybrid (BM25 + RRF) |
| :--- | :---: | :---: | :---: |
| **Recall@5** | **1.0000** | **1.0000** | **1.0000** |
| **MRR@5 (Mean Reciprocal Rank)** | **0.9643** | **0.9643** | **0.9286** |
| **Hit@5** | **1.0000** | **1.0000** | **1.0000** |
| **Precision@5** | **0.2286** | **0.2286** | **0.2286** |
| **Mean Latency (ms)** | **0.03 ms** | 198.92 ms | 94.91 ms |
| **Median Latency (p50) (ms)** | **0.02 ms** | 190.39 ms | 88.83 ms |
| **95th Percentile Latency (p95) (ms)** | **0.08 ms** | 263.27 ms | 129.30 ms |
| **Usable Labeled Questions Evaluated** | 14 | 14 | 14 |
| **Unanswerable Questions (Excluded)** | 5 | 5 | 5 |
| **Missing Labels (Excluded)** | 1 | 1 | 1 |
| **Total Benchmark Questions** | 20 | 20 | 20 |

---

### 5.2 Per-Question First Relevant Rank Breakdown

| QID | Category | FAISS First Rank | Supabase First Rank | Hybrid First Rank | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **SYN-Q01** | Single Fact | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Unanimous top rank |
| **SYN-Q02** | Single Fact | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Unanimous top rank |
| **SYN-Q03** | Single Fact | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Unanimous top rank |
| **SYN-Q04** | Single Fact | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | **Rank 2 (RR=0.5)** | Lexical keyword pull on §1 |
| **SYN-Q05** | Single Fact | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Unanimous top rank |
| **SYN-Q06** | Unanswerable | N/A | N/A | N/A | Correctly excluded |
| **SYN-Q07** | Unanswerable | N/A | N/A | N/A | Correctly excluded |
| **SYN-Q08** | Unlabeled | N/A | N/A | N/A | Correctly excluded |
| **SYN-Q09** | Informal Paraphrase | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Unanimous top rank |
| **SYN-Q10** | Informal Paraphrase | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Unanimous top rank |
| **SYN-Q11** | Informal Paraphrase | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | **Rank 2 (RR=0.5)** | Sparse lexical competition |
| **SYN-Q12** | Version Conflict | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | v2.0 active retrieved |
| **SYN-Q13** | Version Conflict | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | v2.0 active retrieved |
| **SYN-Q14** | Multi-Hop | **Rank 2 (RR=0.5)** | **Rank 2 (RR=0.5)** | **Rank 1 (RR=1.0)** | Hybrid lifts §2 to top |
| **SYN-Q15** | Multi-Hop | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Both §1 and §2 in top 2 |
| **SYN-Q16** | Multi-Hop | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Unanimous top rank |
| **SYN-Q17** | Single Fact | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | Rank 1 (RR=1.0) | $400 shift differential |
| **SYN-Q18** | Unanswerable | N/A | N/A | N/A | Correctly excluded |
| **SYN-Q19** | Unanswerable | N/A | N/A | N/A | Correctly excluded |
| **SYN-Q20** | Unanswerable | N/A | N/A | N/A | Correctly excluded |

---

## 6. Analysis of Ranking Variations (SYN-Q04, SYN-Q11, SYN-Q14)

The evaluation revealed notable ranking variations between pure vector retrieval and hybrid retrieval:

### 6.1 SYN-Q04: Dinner Reimbursement Limit
* **Query:** *"What is the daily reimbursement limit for dinner while traveling on company business?"*
* **FAISS & Supabase pgvector:** **Rank 1** ($RR = 1.0000$).
  * The dense vector embedding aligns directly with Section 2 (`2. Expense Reimbursement Schedule`), where the dinner limit ($50.00) and receipt requirement are explicitly tabulated.
* **Hybrid (BM25 + RRF):** **Rank 2** ($RR = 0.5000$).
  * BM25 assigned high lexical score to Section 1 (`1. Meal Per Diem Allowances`) due to frequent occurrences of keywords like *"daily"*, *"meal"*, *"allowance"*, *"reimbursement"*, and *"company business"*.
  * Consequently, RRF scored Section 1 slightly higher than Section 2, moving the target chunk to Rank 2. Both sections remained within the top 2.

### 6.2 SYN-Q11: Intern Remote Work Approval
* **Query:** *"Can an intern work from home or do they need special permission?"*
* **FAISS & Supabase pgvector:** **Rank 1** ($RR = 1.0000$).
  * Dense semantic encoding maps *"intern"* and *"special permission"* directly to Section 1 (`1. Scope and Eligibility`): *"Contract personnel and interns must obtain division director approval for remote working arrangements."*
* **Hybrid (BM25 + RRF):** **Rank 2** ($RR = 0.5000$).
  * BM25 gave high term frequency weight to Section 3 (`3. Equipment and Home Office Allowance`) and Section 2 because they repeatedly contain variations of *"work"* and *"remote"*, causing Section 1 to enter RRF at Rank 2.

### 6.3 SYN-Q14: Business Dinner Receipt & Submission Deadline
* **Query:** *"If I have a business dinner costing $40 during travel, do I need a receipt, and how long do I have to submit the claim?"*
* **FAISS & Supabase pgvector:** **Rank 2** ($RR = 0.5000$).
  * Dense vector similarity placed Section 1 (`1. Meal Per Diem Allowances`) at Rank 1 due to high semantic overlap with traveling business meals. Target Section 2 (`2. Expense Reimbursement Schedule`) was retrieved at Rank 2, and target Section 3 (`3. Submission Guidelines`) was retrieved at Rank 3.
* **Hybrid (BM25 + RRF):** **Rank 1** ($RR = 1.0000$).
  * The query includes the exact lexical keyword *"dinner"*, which appears prominently in the Section 2 table. BM25 placed Section 2 at Rank 1 with high sparse scoring. When fused with dense search via RRF, Section 2 took Rank 1 overall, demonstrating how BM25 compensates for dense semantic dilution in multi-part queries.

---

## 7. Benchmark Label Audit & Verification (SYN-Q14 and SYN-Q15)

Prior to running the comparative evaluation, a focused audit of compound questions was completed:

### 7.1 SYN-Q14 Audit & Label Correction
* **Issue Identified:** SYN-Q14 requires two distinct facts from `POL-TE-002`: the dinner receipt requirement (Section 2) and the 30-day/60-day submission deadline (Section 3). The original benchmark listed only Section 2.
* **Correction Applied:**
  * `section` updated to: `"2. Expense Reimbursement Schedule, 3. Submission Guidelines"`
  * `evidence` updated to contain verbatim text from both chunks:
    `"| Dinner | $50.00 | Yes | ; Expense claims must be submitted within 30 calendar days of trip conclusion via the corporate expense portal. Failure to submit within 60 days forfeits reimbursement rights."`
* **Verification Result:** Both sections were confirmed verbatim in the corpus. `EvaluationHarness` successfully parsed both sections into `relevant_section_headings`, achieving `Recall@5 = 1.0` and `Hit@5 = 1`.

### 7.2 SYN-Q15 Audit & Label Correction
* **Issue Identified:** SYN-Q15 requires core working hours (10:00 AM – 4:00 PM) from Section 2 and minimum tenure (3 months) from Section 1 of `POL-RW-001`. The previous entry omitted Section 1 from `section` and combined them into an informal summary.
* **Correction Applied:**
  * `section` updated to: `"1. Scope and Eligibility, 2. Core Working Hours and Availability"`
  * `evidence` updated to verbatim chunk excerpts:
    `"This policy applies to all full-time regular employees with at least 3 months of continuous tenure. ; Remote employees must remain accessible via internal messaging platforms and corporate email between 10:00 AM and 4:00 PM local time."`
* **Verification Result:** Both excerpts match chunk text verbatim. Both chunks were retrieved at Rank 1 and Rank 2, achieving `Recall@5 = 1.0` and `Hit@5 = 1`.

---

## 8. Evaluation Limitations

1. **Synthetic Corpus Scale:** The evaluation corpus comprises 15 active policy chunks. While structurally representative of enterprise markdown, HTML, docx, and tabular formats, small candidate pool size reduces the likelihood of false-positive semantic drift.
2. **Usable Label Sample Size:** With 14 usable answerable questions, statistical confidence intervals for MRR and Recall are sensitive to individual rank shifts (a single shift from Rank 1 to Rank 2 represents a $\Delta \text{MRR}$ of $\approx 0.0357$).
3. **Latency Measurement Boundary & Variance:** Latency measurements isolate **index search and RPC round-trip overhead**. Local query embedding generation time ($\approx 15\text{–}25\text{ ms}$ on CPU for `all-mpnet-base-v2`) is intentionally excluded so database search performance can be measured independently. Latency varies naturally across test runs due to CPU load, memory caching, and network conditions; these measurements represent point-in-time synthetic test runs rather than fixed production guarantees.
4. **Cloud Network RTT:** Supabase pgvector latency reflects WAN network round-trip time between the local runtime and the cloud-hosted Supabase database instance, whereas FAISS operates entirely in local CPU memory.

---

## 9. Conclusion & Recommended Next Steps

### 9.1 Key Conclusions
1. **Accuracy Parity Between Dense Engines:** FAISS and Supabase pgvector RPC produce identical candidate rankings and accuracy across all 14 evaluated queries ($\text{Recall@5} = 1.0000$, $\text{MRR@5} = 0.9643$, $\text{Hit@5} = 1.0000$). This confirms that the PL/pgSQL stored procedure `match_policy_chunks` faithfully replicates local dense cosine similarity search.
2. **Hybrid Advantage on Exact Keywords:** Hybrid retrieval (BM25 + RRF) successfully elevated Section 2 to Rank 1 on `SYN-Q14` due to exact keyword reinforcement, illustrating why hybrid retrieval is preferred for enterprise queries containing specific terminology, allowances, or table headers.
3. **Latency Profile:** Local in-memory FAISS provides near-instantaneous retrieval ($0.03\text{ ms}$ mean, $0.02\text{ ms}$ p50), making it ideal for local offline development. Supabase pgvector RPC operates at $198.92\text{ ms}$ mean ($190.39\text{ ms}$ p50, $263.27\text{ ms}$ p95), reflecting cloud network round-trip overhead. Hybrid retrieval averages $94.91\text{ ms}$ mean ($88.83\text{ ms}$ p50), offering a balanced local hybrid search profile.

### 9.2 Recommended Next Steps
1. **Cross-Encoder Reranking Evaluation:** Incorporate a second-stage cross-encoder reranker (e.g. `ms-marco-MiniLM-L-6-v2`) on top of the candidate pool from Supabase pgvector / Hybrid to resolve remaining Rank 2 ties (such as `SYN-Q04` and `SYN-Q11`).
2. **Benchmark Corpus Expansion:** Add additional synthetic policy documents (e.g., Code of Conduct, Equipment Return, Parental Leave) to scale the corpus to 50+ chunks and expand the benchmark to 50 labeled queries.
3. **Supabase Connection Pooling:** In production deployment, utilize Supabase's transaction pooler (port 6543 / Supavisor) or HTTP keep-alive sessions to reduce network connection handshake overhead and improve p95 latency.
