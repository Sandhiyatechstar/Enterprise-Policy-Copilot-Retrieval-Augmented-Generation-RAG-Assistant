"""
Command-Line Evaluation Runner for Enterprise Policy Copilot.

Supports two evaluation modes:
1. Benchmark Mode (--mode benchmark):
   Evaluates retrieval metrics (Recall@5, MRR, Hit@5, Precision@5) and automated guardrail checks
   over a QA benchmark CSV schema:
   qid, question, gold_answer, source_doc_id, source_file, section, question_type, evidence

   Separates usable labels from missing labels without penalizing missing labels.
   Explicitly notes that retrieval metrics do not imply factual answer correctness.

2. Query-Log Mode (--mode query_log):
   Evaluates search workload telemetry, latency, empty retrieval rates, and policy hit distributions
   over an intranet search logs CSV schema:
   timestamp, employee_dept, office, query_text, old_keyword_search_clicked, ticket_raised_after

   Explicitly notes that search logs lack gold answers; answer accuracy is not claimed.

Data Privacy & Security Guarantee:
- Never prints or exports raw employee queries, policy text, gold answers, evidence text,
  department names, or office names.
- All exported reports contain only aggregate statistics and privacy compliance metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.evaluation.evaluation_harness import EvaluationHarness
from src.pipeline import EnterprisePolicyCopilot


class DeterministicMockEmbeddingModel:
    """Fast deterministic mock embedding model for testing without downloading external weights."""

    def __init__(self, dimension: int = 64):
        self.dim = dimension

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences, **kwargs):
        if isinstance(sentences, str):
            sentences = [sentences]
        embeddings = []
        for s in sentences:
            vec = np.zeros(self.dim, dtype=np.float32)
            tokens = re.findall(r"\b[a-z0-9]+\b", s.lower())
            for t in tokens:
                h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        return np.array(embeddings, dtype=np.float32)


def parse_args(args=None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run local evaluation harness for Enterprise Policy Copilot."
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        required=True,
        help="Path to evaluation CSV file (benchmark questions or query logs).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["benchmark", "query_log"],
        default="benchmark",
        help="Evaluation mode: 'benchmark' for QA retrieval evaluation, 'query_log' for telemetry logs.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Cutoff rank for retrieval evaluation (default: 5).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="reports",
        help="Directory to save the sanitized evaluation report (default: 'reports').",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Optional custom report filename (default: auto-generated based on mode).",
    )
    parser.add_argument(
        "--documents_dir",
        type=str,
        default="data/sample/fixtures",
        help="Directory containing policy fixtures to index (default: 'data/sample/fixtures').",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=True,
        help="Scan document directory subdirectories recursively (default: True).",
    )
    parser.add_argument(
        "--no_recursive",
        action="store_false",
        dest="recursive",
        help="Do not scan document directory subdirectories recursively.",
    )
    parser.add_argument(
        "--register",
        type=str,
        default="data/sample/synthetic_document_register.json",
        help="Path to synthetic document register (default: 'data/sample/synthetic_document_register.json').",
    )
    parser.add_argument(
        "--as_of_date",
        type=str,
        default="2025-06-01",
        help="Evaluation as-of date override ('YYYY-MM-DD').",
    )
    parser.add_argument(
        "--chunk_strategy",
        type=str,
        default="section_aware",
        choices=["section_aware", "fixed_size", "sentence_window"],
        help="Chunking strategy for document indexing (default: 'section_aware').",
    )
    parser.add_argument(
        "--enable_reranking",
        action="store_true",
        help="Enable second-stage Cross-Encoder re-ranking.",
    )
    parser.add_argument(
        "--mock_embeddings",
        action="store_true",
        help="Use fast deterministic local mock embeddings for testing without network downloads.",
    )
    return parser.parse_args(args)


def main(args=None) -> int:
    """Execute evaluation pipeline and export sanitized aggregate report."""
    parsed = parse_args(args)

    csv_path = Path(parsed.csv_path)
    if not csv_path.is_file():
        print(f"[ERROR] Specified CSV path does not exist: {csv_path}", file=sys.stderr)
        return 1

    doc_dir = Path(parsed.documents_dir)
    if not doc_dir.is_dir():
        print(f"[ERROR] Documents directory does not exist: {doc_dir}", file=sys.stderr)
        return 1

    out_dir = Path(parsed.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("      ENTERPRISE POLICY COPILOT — LOCAL EVALUATION HARNESS       ")
    print("=================================================================")
    print(f"Mode:             {parsed.mode.upper()}")
    print(f"CSV Path:         {csv_path}")
    print(f"Policy Fixtures:  {doc_dir}")
    print(f"Cutoff Rank (k):  {parsed.k}")
    print(f"As-of Date:       {parsed.as_of_date}")
    print("Privacy:          STRICT SANITIZATION ACTIVE (Zero raw text/employee data exported)")
    print("-----------------------------------------------------------------")

    # 1. Initialize Copilot and Index Policy Documents
    print("[1/3] Indexing policy documents...")
    emb_model = DeterministicMockEmbeddingModel(dimension=64) if parsed.mock_embeddings else None

    copilot = EnterprisePolicyCopilot(
        register=parsed.register if Path(parsed.register).is_file() else None,
        as_of_date=parsed.as_of_date,
        chunk_strategy=parsed.chunk_strategy,
        enable_reranking=parsed.enable_reranking,
        embedding_model=emb_model,
    )
    total_chunks = copilot.load_and_index_documents(
        documents_dir=doc_dir,
        recursive=parsed.recursive,
        filter_active_versions=True,
    )
    print(f"      Successfully indexed {total_chunks} chunks across active policy documents.")

    # 2. Run Evaluation Harness
    harness = EvaluationHarness(copilot=copilot, k=parsed.k, as_of_date=parsed.as_of_date)

    if parsed.mode == "benchmark":
        print("[2/3] Running benchmark retrieval & generation evaluation...")
        report = harness.run_evaluation(questions_source=csv_path)

        out_name = parsed.output_name or "benchmark_evaluation_report.json"
        out_path = out_dir / out_name
        # Strictly sanitize export: strip per-question text
        report.save_json(out_path, sanitize=True)

        print("[3/3] Evaluation complete. Summary Results:")
        ret = report.retrieval_summary
        gen = report.generation_summary
        ref = report.refusal_summary

        print("\n--- RETRIEVAL METRICS (EVIDENCE RETRIEVAL ONLY) ---")
        print(f"  Total Questions Evaluated:  {ret['total_questions']}")
        print(f"  Usable Source Labels:       {ret['usable_labels_count']}")
        print(f"  Missing / Unusable Labels:  {ret['unusable_labels_count']} (excluded from failure count)")
        print(f"  Unanswerable Questions:     {ret['unanswerable_questions_count']}")
        print(f"  Mean Recall@{parsed.k}:             {ret['mean_recall_at_k']:.4f}")
        print(f"  MRR@{parsed.k}:                     {ret['mrr']:.4f}")
        print(f"  Mean Hit@{parsed.k}:                {ret['mean_hit_at_k']:.4f}")
        print(f"  Mean Precision@{parsed.k}:          {ret['mean_precision_at_k']:.4f}")
        print(f"  Mean Latency:               {ret['mean_latency_ms']:.2f} ms (p50: {ret['p50_latency_ms']:.2f} ms, p95: {ret['p95_latency_ms']:.2f} ms)")
        print(f"  * Note: {ret['notes']}")

        print("\n--- AUTOMATED GENERATION & CITATION CHECKS ---")
        print(f"  Answerable Questions:       {gen['total_answerable_questions']}")
        print(f"  Grounded Answer Rate:       {gen['grounded_answer_rate'] * 100:.1f}%")
        print(f"  Valid Citation Rate:        {gen['valid_citation_rate'] * 100:.1f}%")
        print(f"  Superseded Version Rate:    {gen['superseded_citation_rate'] * 100:.1f}%")
        print(f"  Mean Evidence Coverage:     {gen['mean_evidence_coverage'] * 100:.1f}%")
        print(f"  * Note: {gen['notes']}")

        print("\n--- SAFETY & REFUSAL COMPLIANCE ---")
        print(f"  Unanswerable Questions:     {ref['total_unanswerable_questions']}")
        print(f"  Refusal Accuracy:           {ref['refusal_accuracy'] * 100:.1f}%")
        print(f"  HR Routing Compliance:      {ref['routing_compliance_rate'] * 100:.1f}%")
        print(f"  Hallucinated Citations:     {ref['hallucinated_citations_count']}")

        print(f"\n[OUTPUT] Sanitized aggregate report saved to: {out_path}\n")

    else:
        # Query Log Mode
        print("[2/3] Running search telemetry & workload evaluation...")
        log_report = harness.evaluate_query_logs(query_logs_source=csv_path, top_k=parsed.k)

        out_name = parsed.output_name or "query_log_evaluation_report.json"
        out_path = out_dir / out_name
        log_report.save_json(out_path)

        print("[3/3] Telemetry evaluation complete. Workload Summary:")
        w = log_report.workload_summary
        corr = log_report.telemetry_correlation_summary

        print("\n--- WORKLOAD & RETRIEVAL TELEMETRY ---")
        print(f"  Total Queries Processed:    {w['total_queries_processed']}")
        print(f"  Empty Retrieval Count:      {w['empty_retrieval_count']} ({w['empty_retrieval_rate'] * 100:.1f}%)")
        print(f"  Pipeline Errors:            {w['error_count']}")
        print(f"  Mean Retrieval Latency:     {w['mean_latency_ms']:.2f} ms")
        print(f"  Median Latency (p50):       {w['p50_latency_ms']:.2f} ms")
        print(f"  95th Percentile (p95):      {w['p95_latency_ms']:.2f} ms")
        print(f"  Min / Max Latency:          {w['min_latency_ms']:.2f} ms / {w['max_latency_ms']:.2f} ms")

        print("\n--- RETRIEVED POLICY DOCUMENT DISTRIBUTION (AGGREGATE) ---")
        for doc_id, count in log_report.retrieved_policy_distribution.items():
            print(f"  {doc_id:15s} : {count} top-k hits")

        print("\n--- SEARCH TELEMETRY CORRELATION (AGGREGATE) ---")
        print(f"  Old Search Clicked:         {corr['old_keyword_search_clicked_count']} ({corr['click_through_rate'] * 100:.1f}%)")
        print(f"  Tickets Raised After:       {corr['ticket_raised_after_count']} ({corr['ticket_escalation_rate'] * 100:.1f}%)")
        print(f"  * Note: {log_report.disclaimer}")

        print(f"\n[OUTPUT] Sanitized aggregate telemetry saved to: {out_path}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
