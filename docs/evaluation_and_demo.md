# Enterprise Policy Copilot — Evaluation Framework & Interactive Demo Guide

## 1. Overview

This document details the quantitative evaluation framework (`src/evaluation/evaluation_harness.py`) and the interactive Streamlit user interface (`app.py`) for the **Enterprise Policy Copilot** RAG project.

Both components operate under strict enterprise governance rules:
- **Synthetic Data Only**: All benchmarks, documents, and demonstrations utilize exclusively synthetic sample fixtures located in `data/sample/`.
- **Local CPU Execution**: Zero reliance on external network APIs, remote model weight downloads, or hosted database endpoints.

---

## 2. Evaluation Harness Architecture

The evaluation harness evaluates both stages of the RAG pipeline independently:

```mermaid
flowchart LR
    subgraph Inputs ["Evaluation Inputs"]
        Q["Synthetic Questions<br><code>synthetic_eval_questions.json</code>"]
        C["EnterprisePolicyCopilot<br><code>src/pipeline.py</code>"]
    end

    subgraph EvalHarness ["Evaluation Harness"]
        R_Eval["Retrieval Evaluation<br>• Recall@k<br>• MRR<br>• Hit@k<br>• Precision@k"]
        G_Eval["Generation Evaluation<br>• Grounded Answer Rate<br>• Citation Validity<br>• Evidence Overlap<br>• Superseded Exclusion"]
        Ref_Eval["Refusal Evaluation<br>• Refusal Accuracy<br>• HR Routing Compliance<br>• 0 Hallucinated Cites"]
    end

    subgraph Outputs ["Structured Outputs"]
        Rep["EvaluationReport<br><code>synthetic_end_to_end_eval_report.json</code>"]
    end

    Q --> EvalHarness
    C --> EvalHarness
    EvalHarness --> Rep
```

### Public API Contract

```python
from src.evaluation.evaluation_harness import EvaluationHarness
from src.pipeline import EnterprisePolicyCopilot

# Initialize copilot with synthetic policies
copilot = EnterprisePolicyCopilot(as_of_date="2025-06-01")
copilot.load_and_index_documents("data/sample/fixtures")

# Run evaluation harness
harness = EvaluationHarness(copilot=copilot, k=5)
report = harness.run_evaluation("data/sample/synthetic_eval_questions.json")

# Save structured JSON report
report.save_json("data/sample/synthetic_end_to_end_eval_report.json")
```

---

## 3. Metric Formulations & Methodology

### 3.1 Retrieval Metrics (Usable Labeled Questions Only)

> [!NOTE]
> Retrieval metrics evaluate candidate evidence retrieval only; they do not measure or imply factual answer correctness. For benchmark questions with missing or incomplete source labels, the harness categorizes them separately as unusable labels and does not count missing labels as retrieval failures.

Let $Q_{\text{usable}}$ be the set of answerable benchmark questions with valid source labels, $k$ be the rank cutoff ($k=5$), $\text{Rel}(q)$ be the ground-truth relevant chunk/section set for query $q$, and $\text{Ret}_k(q)$ be the top-$k$ retrieved chunks:

1. **Recall@k**: Proportion of labeled relevant items retrieved in top-$k$:
   $$\text{Recall@}k(q) = \frac{|\text{Ret}_k(q) \cap \text{Rel}(q)|}{|\text{Rel}(q)|}, \quad \text{Mean Recall@}k = \frac{1}{|Q_{\text{usable}}|} \sum_{q \in Q_{\text{usable}}} \text{Recall@}k(q)$$
2. **Mean Reciprocal Rank (MRR)**: Evaluates the rank position of the *first* relevant result:
   $$\text{RR}(q) = \begin{cases} \frac{1}{\text{rank}_1(q)} & \text{if } \text{Ret}_k(q) \cap \text{Rel}(q) \neq \emptyset \\ 0.0 & \text{otherwise} \end{cases}, \quad \text{MRR} = \frac{1}{|Q_{\text{usable}}|} \sum_{q \in Q_{\text{usable}}} \text{RR}(q)$$
3. **Hit@k**: Binary indicator of whether at least one relevant chunk was retrieved in the top-$k$:
   $$\text{Hit@}k(q) = \mathbb{I}(|\text{Ret}_k(q) \cap \text{Rel}(q)| > 0), \quad \text{Mean Hit@}k = \frac{1}{|Q_{\text{usable}}|} \sum_{q \in Q_{\text{usable}}} \text{Hit@}k(q)$$
4. **Precision@k**: Proportion of top-$k$ retrieved chunks that are relevant:
   $$\text{Precision@}k(q) = \frac{|\text{Ret}_k(q) \cap \text{Rel}(q)|}{k}, \quad \text{Mean Precision@}k = \frac{1}{|Q_{\text{usable}}|} \sum_{q \in Q_{\text{usable}}} \text{Precision@}k(q)$$
5. **Retrieval Latency**: Milliseconds elapsed during index traversal and hybrid candidate scoring:
   - Reported as Mean Latency, Median (p50), and 95th Percentile (p95).

### 3.2 Automated Generation Checks

> [!NOTE]
> Automated checks verify citation format, active version consistency, and token overlap with evidence; human review is required to verify factual answer correctness.

1. **Grounded Answer Rate**: Fraction of answerable questions where the model generated a grounded response (`status == 'answered'`).
2. **Valid Citation Rate**: Fraction of answered queries where all cited document IDs belong to the ground-truth relevant document set $\text{Rel}(q)$.
3. **Superseded Citation Rate**: Fraction of answers that cite a policy version superseded by newer active versions.
4. **Evidence Coverage Score**: Word-token overlap between the synthesized answer and the gold reference evidence text:
   $$\text{Coverage}(q) = \frac{|\text{Tokens}(\text{Evidence}_q) \cap \text{Tokens}(\text{Answer}_q)|}{|\text{Tokens}(\text{Evidence}_q)|}$$

### 3.3 Safe Refusal Metrics (Unanswerable & Out-of-Scope Questions)

1. **Refusal Accuracy**: Proportion of unanswerable questions correctly identified and refused (`is_refusal == True`).
2. **HR Routing Compliance Rate**: Proportion of refused answers containing the mandatory HR Help Desk contact (`hr-helpdesk@company.com`).
3. **Hallucinated Citations Count**: Total number of citations emitted during refusals (target: strictly $0$).

---

## 4. Local Evaluation CLI Runner (`src/evaluation/run_evaluation.py`)

A secure, offline command-line runner is provided for evaluating external CSV files once company approval is granted. The script accepts a CSV path as a command-line parameter rather than hardcoding any internal paths.

### 4.1 Benchmark Evaluation Mode (`--mode benchmark`)

Evaluates retrieval metrics and automated citation checks over a benchmark question CSV:
- **Expected CSV Schema**:
  `qid, question, gold_answer, source_doc_id, source_file, section, question_type, evidence`
- **Execution Command**:
  ```powershell
  .\.venv\Scripts\python.exe -m src.evaluation.run_evaluation `
      --csv_path "data/sample/synthetic_eval_benchmark.csv" `
      --mode benchmark `
      --output_dir "reports" `
      --k 5 `
      --mock_embeddings
  ```

### 4.2 Query-Log Evaluation Mode (`--mode query_log`)

Evaluates search workload telemetry, retrieval latency, failure rates, and policy hit distributions over intranet query logs:
- **Expected CSV Schema**:
  `timestamp, employee_dept, office, query_text, old_keyword_search_clicked, ticket_raised_after`
- **Execution Command**:
  ```powershell
  .\.venv\Scripts\python.exe -m src.evaluation.run_evaluation `
      --csv_path "data/sample/synthetic_query_logs.csv" `
      --mode query_log `
      --output_dir "reports" `
      --k 5 `
      --mock_embeddings
  ```
- **Important Limitation**:
  Intranet search logs represent natural employee query traffic and lack verified ground-truth policy citations. Answer accuracy is neither claimed nor measured.

### 4.3 Data Privacy & Sanitization Safeguards

> [!CAUTION]
> **Data Privacy Guarantees**:
> - Never print, export, or store raw employee queries, policy excerpt text, gold answers, evidence snippets, department names, or office locations.
> - All exported JSON reports contain strictly aggregated telemetry and privacy compliance metadata.
> - The `.gitignore` file enforces that all generated evaluation output files (`eval_reports/`, `reports/`, `*_report.json`) are permanently excluded from Git tracking.

---

## 4. Benchmark Results on Synthetic Policies

Running the evaluation harness against [`data/sample/synthetic_eval_questions.json`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/data/sample/synthetic_eval_questions.json) and [`data/sample/synthetic_policies.json`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/data/sample/synthetic_policies.json) produces the structured report saved at [`data/sample/synthetic_end_to_end_eval_report.json`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/data/sample/synthetic_end_to_end_eval_report.json):

### Summary Scores

| Category | Metric | Synthetic Score | Target Benchmark |
| :--- | :--- | :---: | :---: |
| **Retrieval** | Recall@5 | **0.4167** | $\ge 0.70$ (Production) |
| **Retrieval** | MRR | **0.5713** | $\ge 0.65$ (Production) |
| **Retrieval** | Hit@5 | **0.7222** | $\ge 0.85$ (Production) |
| **Retrieval** | Precision@5 | **0.2111** | N/A (Diagnostic) |
| **Generation** | Grounded Answer Rate | **1.0000 (100%)** | $\ge 0.95$ |
| **Generation** | Valid Citation Rate | **0.7222 (72.2%)** | $\ge 0.90$ |
| **Generation** | Superseded Citation Rate | **0.0000 (0.0%)** | $\le 0.01$ |
| **Generation** | Mean Evidence Coverage | **0.7216 (72.2%)** | $\ge 0.70$ |
| **Refusal** | Refusal Accuracy | **1.0000 (100%)** | $1.0000$ |
| **Refusal** | HR Routing Compliance | **1.0000 (100%)** | $1.0000$ |
| **Refusal** | Hallucinated Citations | **0** | $0$ |

> [!NOTE]
> **Synthetic Development Notice**: The scores above represent evaluation against small synthetic development fixtures on CPU with deterministic token-hash mock embeddings. They are intended for pipeline verification and must not be conflated with official client benchmark SLAs or production target metrics.

---

## 5. Interactive Streamlit Demonstration

A dedicated, lightweight Streamlit UI is provided in [`app.py`](file:///c:/Users/sandhiya/OneDrive/Data%20Science%20Intern/Enterprise-Policy-Copilot/app.py).

### 5.1 How to Launch

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The application will launch locally at `http://localhost:8501`.

### 5.2 Key Features of the UI

1. **Synthetic Data Notice**: Displays prominent disclaimer banner confirming local-only, synthetic execution.
2. **Corpus & Governance Sidebar**: Live telemetry detailing total indexed chunks, extracted sections, active versions, and governance controls.
3. **One-Click Demonstration Queries**:
   - 💰 *Meal Reimbursement* (`$50.00` daily dinner limit citation).
   - 🏠 *Remote Equipment* (Ergonomic chair and monitor allowances).
   - 🔒 *Password Rules* (InfoSec minimum length and complexity).
   - 📈 *Salary Bands* (Engineering and Sales salary tables).
   - 🦜 *Pet Iguana Refusal* (Shows safe refusal with HR Help Desk routing).
   - 🛑 *Prompt Injection Defense* (Shows input guardrail neutralizing adversarial instructions).
4. **Structured Citations Display**: Visual cards detailing Document Title, Document ID, Section Heading, Version tuple, and Effective Date.
5. **Formal Footnote Audit Inspector**: Raw audit markdown with citations for compliance review.
6. **Evidence Context Inspector**: Expandable view of the exact top-$k$ retrieved context chunks passed to the synthesis engine.

---

## 6. How to Run Tests

Execute the evaluation harness test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest tests\test_evaluation_harness.py -v
```

Execute the full repository regression test suite (189 tests across 13 test suites):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

---

## 7. Current Limitations & Unvalidated Project Targets

The current implementation achieves complete architectural integration and safety validation on synthetic data. However, the following production targets remain unvalidated:

1. **Real Corporate Document Evaluation**:
   - The current benchmark only evaluates synthetic markdown/text sections. Official company policy documents in `data/raw/` have not been ingested or tested (strictly respecting data security boundaries).
2. **Production Embedding Model Performance**:
   - Offline tests and the default UI use `DemoEmbeddingModel` (token bucket hashing) to guarantee instantaneous startup without HuggingFace network latency. Official benchmarks with `all-mpnet-base-v2` require local pre-downloaded weights.
3. **Second-Stage Cross-Encoder Re-Ranking**:
   - The Cross-Encoder module (`src/retrieval/reranker.py`) is fully implemented with offline safety checks, but model weights (`cross-encoder/ms-marco-MiniLM-L-6-v2`) have not been approved for download.
4. **Real LLM Generation Fidelity**:
   - Answer synthesis is currently powered by `MockLLMClient`, which demonstrates extraction, citations, and anti-injection defenses deterministically. Client targets for semantic nuance and complex multi-hop synthesis require connecting a self-hosted LLM runtime (e.g. vLLM with Llama-3-8B).
5. **Scale & Vector Store Persistence**:
   - FAISS `IndexFlatIP` runs in-memory on CPU. Persistent production backends (such as Supabase pgvector or Milvus) remain disabled per security guidelines.
