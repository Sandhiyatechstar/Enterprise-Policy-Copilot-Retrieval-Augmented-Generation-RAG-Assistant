"""
Unit and Integration Tests for Evaluation Workflow and CLI Runner.

Tests:
1. Benchmark CSV parsing and normalization across the required schema:
   qid, question, gold_answer, source_doc_id, source_file, section, question_type, evidence.
2. Label usability tracking:
   Verifying that questions with missing source labels are categorized as unusable labels
   and excluded from retrieval evaluation denominators without being penalized as retrieval failures.
3. Latency tracking:
   Verifying retrieval latency benchmarking and statistics (mean, median/p50, p95).
4. Query-log telemetry evaluation:
   Verifying workload latency, empty retrieval rates, and aggregate policy distribution
   over intranet search logs CSV without gold answers.
5. Strict privacy preservation:
   Verifying that sanitized exports and query-log reports contain zero raw queries,
   zero gold answers, zero evidence text, zero department names, and zero office locations.
6. Command-line interface (CLI) execution of run_evaluation.py in both benchmark and query_log modes.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.evaluation import (
    EvaluationHarness,
    EvaluationReport,
    QueryLogReport,
)
from src.evaluation.run_evaluation import main, parse_args
from src.pipeline import EnterprisePolicyCopilot


class DeterministicMockEmbeddingModel:
    """Fast deterministic mock embedding model for evaluation tests."""

    def __init__(self, dimension: int = 64):
        self.dim = dimension

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences, **kwargs):
        import hashlib
        import re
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


class TestEvaluationWorkflow(unittest.TestCase):
    """Test suite for evaluation CSV processing, latency benchmarking, and query-log mode."""

    @classmethod
    def setUpClass(cls):
        cls.fixtures_dir = Path("data/sample/fixtures")
        cls.register_path = Path("data/sample/synthetic_document_register.json")
        cls.benchmark_csv = Path("data/sample/synthetic_eval_benchmark.csv")
        cls.query_logs_csv = Path("data/sample/synthetic_query_logs.csv")

    def setUp(self):
        self.embedding_model = DeterministicMockEmbeddingModel(dimension=64)
        self.copilot = EnterprisePolicyCopilot(
            embedding_model=self.embedding_model,
            register=self.register_path if self.register_path.is_file() else None,
            as_of_date="2025-06-01",
        )
        self.copilot.load_and_index_documents(
            documents_dir=self.fixtures_dir,
            recursive=False,
            filter_active_versions=True,
        )
        self.harness = EvaluationHarness(copilot=self.copilot, k=5, as_of_date="2025-06-01")

    def test_load_questions_from_benchmark_csv(self):
        """Verify CSV loading maps schema columns correctly into normalized structures."""
        questions = self.harness.load_questions(self.benchmark_csv)
        self.assertGreater(len(questions), 0)

        # Check first question fields
        q0 = questions[0]
        self.assertEqual(q0["qid"], "SYN-Q01")
        self.assertIn("annual leave", q0["question"].lower())
        self.assertIn("POL-AL-001", q0["relevant_doc_ids"])
        self.assertIn("1. Entitlement", q0["relevant_section_headings"])
        self.assertTrue(q0["has_usable_label"])
        self.assertFalse(q0["is_unanswerable"])

    def test_missing_source_labels_handling(self):
        """Verify questions with missing source labels are identified without counting as failures."""
        questions = self.harness.load_questions(self.benchmark_csv)
        unlabeled = [q for q in questions if not q["has_usable_label"]]
        self.assertGreaterEqual(len(unlabeled), 1)

        # Run evaluation and check that missing labels are excluded from retrieval failure calculations
        report = self.harness.run_evaluation(self.benchmark_csv)
        ret_sum = report.retrieval_summary

        self.assertGreater(ret_sum["usable_labels_count"], 0)
        self.assertGreater(ret_sum["unusable_labels_count"], 0)
        self.assertEqual(
            ret_sum["usable_labels_count"] + ret_sum["unusable_labels_count"] + ret_sum["unanswerable_questions_count"],
            ret_sum["total_questions"]
        )
        # Evaluated retrieval count must equal usable_labels_count
        self.assertEqual(ret_sum["evaluated_for_retrieval_count"], ret_sum["usable_labels_count"])

    def test_retrieval_latency_benchmarking(self):
        """Verify retrieval latency is tracked and statistical summaries are computed."""
        report = self.harness.run_evaluation(self.benchmark_csv)
        ret_sum = report.retrieval_summary

        self.assertIn("mean_latency_ms", ret_sum)
        self.assertIn("p50_latency_ms", ret_sum)
        self.assertIn("p95_latency_ms", ret_sum)
        self.assertGreaterEqual(ret_sum["mean_latency_ms"], 0.0)
        self.assertGreaterEqual(ret_sum["max_latency_ms"], ret_sum["min_latency_ms"])

    def test_query_log_evaluation_mode(self):
        """Verify query-log mode processes telemetry logs, latencies, and policy distribution."""
        log_report = self.harness.evaluate_query_logs(self.query_logs_csv, top_k=5)

        self.assertIsInstance(log_report, QueryLogReport)
        w = log_report.workload_summary
        self.assertEqual(w["total_queries_processed"], 8)
        self.assertGreaterEqual(w["mean_latency_ms"], 0.0)
        self.assertIn("empty_retrieval_rate", w)

        # Check telemetry correlation metrics
        corr = log_report.telemetry_correlation_summary
        self.assertGreater(corr["old_keyword_search_clicked_count"], 0)
        self.assertGreater(corr["ticket_raised_after_count"], 0)

        # Check retrieved policy distribution is populated
        self.assertIsInstance(log_report.retrieved_policy_distribution, dict)
        self.assertGreater(len(log_report.retrieved_policy_distribution), 0)

    def test_strict_privacy_sanitization_in_reports(self):
        """Verify that sanitized reports omit raw questions, answers, evidence, and employee metadata."""
        # 1. Benchmark Report Sanitization
        report = self.harness.run_evaluation(self.benchmark_csv)
        with tempfile.TemporaryDirectory() as tmp_dir:
            bench_file = Path(tmp_dir) / "bench_report.json"
            report.save_json(bench_file, sanitize=True)

            with open(bench_file, "r", encoding="utf-8") as f:
                bench_data = json.load(f)

            # Ensure no per-question details are serialized
            self.assertNotIn("per_question_results", bench_data)
            self.assertIn("retrieval_summary", bench_data)
            self.assertIn("generation_summary", bench_data)
            self.assertIn("privacy_compliance", bench_data)

            # Check that raw query text is never leaked anywhere in serialized JSON
            dumped_str = json.dumps(bench_data).lower()
            self.assertNotIn("monkey", dumped_str)
            self.assertNotIn("interns", dumped_str)

        # 2. Query Log Report Sanitization
        log_report = self.harness.evaluate_query_logs(self.query_logs_csv, top_k=5)
        with tempfile.TemporaryDirectory() as tmp_dir:
            log_file = Path(tmp_dir) / "query_log_report.json"
            log_report.save_json(log_file)

            with open(log_file, "r", encoding="utf-8") as f:
                log_data = json.load(f)

            dumped_log = json.dumps(log_data).lower()
            # Verify employee departments and offices are NEVER stored in exported report
            self.assertNotIn("engineering", dumped_log)
            self.assertNotIn("london", dumped_log)
            self.assertNotIn("new york", dumped_log)
            self.assertNotIn("san francisco", dumped_log)
            self.assertNotIn("query_text", dumped_log)

    def test_cli_execution_benchmark_mode(self):
        """Verify running run_evaluation.py CLI in benchmark mode on synthetic CSV."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            cmd_args = [
                "--csv_path", str(self.benchmark_csv),
                "--mode", "benchmark",
                "--output_dir", tmp_dir,
                "--documents_dir", str(self.fixtures_dir),
                "--register", str(self.register_path),
                "--k", "5",
                "--mock_embeddings",
            ]
            exit_code = main(cmd_args)
            self.assertEqual(exit_code, 0)

            out_file = Path(tmp_dir) / "benchmark_evaluation_report.json"
            self.assertTrue(out_file.is_file())

            with open(out_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertIn("retrieval_summary", saved)
            self.assertNotIn("per_question_results", saved)

    def test_cli_execution_query_log_mode(self):
        """Verify running run_evaluation.py CLI in query_log mode on synthetic CSV."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            cmd_args = [
                "--csv_path", str(self.query_logs_csv),
                "--mode", "query_log",
                "--output_dir", tmp_dir,
                "--documents_dir", str(self.fixtures_dir),
                "--register", str(self.register_path),
                "--k", "5",
                "--mock_embeddings",
            ]
            exit_code = main(cmd_args)
            self.assertEqual(exit_code, 0)

            out_file = Path(tmp_dir) / "query_log_evaluation_report.json"
            self.assertTrue(out_file.is_file())

            with open(out_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertIn("workload_summary", saved)
            self.assertIn("retrieved_policy_distribution", saved)

    def test_recursive_version_indexing(self):
        """Verify that recursive fixture ingestion indexes active policy versions and excludes inactive ones."""
        copilot = EnterprisePolicyCopilot(
            embedding_model=self.embedding_model,
            register=self.register_path,
            as_of_date="2025-06-01",
        )
        copilot.load_and_index_documents(
            documents_dir=self.fixtures_dir,
            recursive=True,
            filter_active_versions=True,
        )
        indexed_docs = {s["doc_id"]: s.get("version") for s in copilot._indexed_sections}
        self.assertIn("POL-AL-001", indexed_docs)
        self.assertIn(indexed_docs["POL-AL-001"], ("2.0", "v2.0"))
        self.assertIn("POL-RW-001", indexed_docs)
        self.assertIn(indexed_docs["POL-RW-001"], ("2.0", "v2.0"))

    def test_section_heading_normalization(self):
        """Verify conservative section heading normalization matches numbered and unnumbered formats."""
        from src.evaluation.evaluation_harness import normalize_section_heading, section_headings_match

        self.assertEqual(normalize_section_heading("3. Equipment and Home Office Allowance"), "equipment and home office allowance")
        self.assertEqual(normalize_section_heading("Home Office Equipment"), "home office equipment")
        self.assertTrue(section_headings_match("3. Equipment and Home Office Allowance", "Home Office Equipment"))
        self.assertTrue(section_headings_match("1. Entitlement", "Annual Leave Entitlement"))
        self.assertTrue(section_headings_match("4. Expense Submission Procedure", "expense submission"))
        self.assertFalse(section_headings_match("3. Equipment and Home Office Allowance", "Pet Policy"))

    def test_unanswerable_stock_option_refusal(self):
        """Verify out-of-scope question with incidental word overlap is safely refused without citations."""
        from src.generation.llm_client import MockLLMClient
        from src.generation.prompt_builder import PolicyPromptBuilder, STANDARD_REFUSAL_MESSAGE
        from src.generation.models import RetrievedContextChunk

        # Remote work chunk mentioning contract interns
        chunk = RetrievedContextChunk(
            chunk_id="chunk-test-1",
            chunk_text="Contract interns and temporary workers are not eligible for remote work arrangements.",
            doc_id="POL-RW-001",
            document_title="Remote Work Policy",
            section_heading="1. Eligibility",
            version="v1.0",
            effective_date="2023-01-01",
            relevance_score=0.85,
        )
        builder = PolicyPromptBuilder()
        prompt = builder.build_user_prompt(
            question="What is the stock option vesting schedule for contract interns?",
            chunks=[chunk],
        )
        client = MockLLMClient()
        response = client.generate(prompt)

        self.assertEqual(response, STANDARD_REFUSAL_MESSAGE)
        self.assertIn("HR Help Desk", response)
        self.assertNotIn("POL-RW-001", response)

    def test_syn_q04_gold_section_retrieval_in_top_5(self):
        """Verify synthetic SYN-Q04 retrieves gold section '2. Expense Reimbursement Schedule' in top 5."""
        from src.evaluation.evaluation_harness import section_headings_match

        copilot = EnterprisePolicyCopilot(
            embedding_model=self.embedding_model,
            register=self.register_path,
            as_of_date="2025-06-01",
        )
        copilot.load_and_index_documents(
            documents_dir=self.fixtures_dir,
            recursive=True,
            filter_active_versions=True,
        )

        harness = EvaluationHarness(copilot=copilot, k=5, as_of_date="2025-06-01")
        questions = harness.load_questions(self.benchmark_csv)
        q04 = [q for q in questions if q["qid"] == "SYN-Q04"][0]

        eval_res = harness.evaluate_single_question(q04)

        # Retrieval check: hit@5 must be 1 and recall@5 > 0
        r = eval_res.retrieval
        self.assertEqual(r.hit_at_k, 1)
        self.assertGreater(r.recall_at_k, 0.0)

        # Confirm target section appears in retrieved chunk list
        top_chunks = copilot.retriever.search(query=q04["question"], top_k=5)
        matched_chunks = [
            c for c in top_chunks
            if c.get("doc_id") == "POL-TE-002"
            and section_headings_match(c.get("section_heading"), ["2. Expense Reimbursement Schedule"])
        ]
        self.assertGreaterEqual(len(matched_chunks), 1)

        # Generation & Citation check: correct document cited without error
        g = eval_res.generation
        self.assertFalse(g.is_refusal)
        self.assertTrue(g.valid_citation)
        self.assertIn("POL-TE-002", g.cited_doc_ids)
        self.assertFalse(g.superseded_version_cited)

    def test_cli_error_on_missing_file(self):
        """Verify CLI gracefully returns exit code 1 when CSV does not exist."""
        cmd_args = [
            "--csv_path", "non_existent_file.csv",
            "--mode", "benchmark",
        ]
        exit_code = main(cmd_args)
        self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
