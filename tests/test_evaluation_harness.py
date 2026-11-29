"""
Unit and Integration Tests for the Evaluation Harness Module (src/evaluation/).

Tests:
1. Metric calculations using small known examples (Recall@k, MRR, Hit@k, Precision@k).
2. Handling of missing or malformed evaluation fields.
3. Answerable questions evaluation (grounded answer, valid citation matching).
4. Unanswerable questions evaluation (refusal accuracy, HR Help Desk routing).
5. Citation matching and hallucination detection.
6. Superseded policy version detection.
7. Structured EvaluationReport generation and JSON serialization.
8. End-to-end evaluation run against synthetic benchmark questions.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.evaluation.evaluation_harness import (
    EvaluationHarness,
    EvaluationReport,
    GenerationEvalResult,
    QuestionEvalResult,
    RetrievalEvalResult,
)
from src.generation import (
    MockLLMClient,
    PolicyAnswer,
    PolicyCitation,
    STANDARD_REFUSAL_MESSAGE,
)
from src.pipeline import EnterprisePolicyCopilot


class MockEmbeddingModel:
    """Fast deterministic mock embedding model for evaluation harness tests."""

    def __init__(self, dimension: int = 64):
        self.dim = dimension

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences, **kwargs):
        import re
        if isinstance(sentences, str):
            sentences = [sentences]
        embeddings = []
        for s in sentences:
            vec = np.zeros(self.dim, dtype=np.float32)
            tokens = re.findall(r"\b[a-z0-9]+\b", s.lower())
            for t in tokens:
                vec[abs(hash(t)) % self.dim] += 1.0
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        return np.array(embeddings, dtype=np.float32)


class TestEvaluationHarness(unittest.TestCase):
    """Test suite for the EvaluationHarness and EvaluationReport classes."""

    @classmethod
    def setUpClass(cls):
        cls.synthetic_questions_path = Path("data/sample/synthetic_eval_questions.json")
        cls.fixtures_dir = Path("data/sample/fixtures")
        cls.register_path = Path("data/sample/synthetic_document_register.json")

    def setUp(self):
        self.embedding_model = MockEmbeddingModel(dimension=64)
        self.copilot = EnterprisePolicyCopilot(
            embedding_model=self.embedding_model,
            register=self.register_path,
            as_of_date="2025-06-01",
        )
        self.copilot.load_and_index_documents(
            documents_dir=self.fixtures_dir,
            recursive=False,
            filter_active_versions=True,
        )
        self.harness = EvaluationHarness(copilot=self.copilot, k=5)

    def test_known_retrieval_metrics_calculation(self):
        """Verify metric calculation on small, deterministic mock example."""
        q_item = {
            "qid": "TEST-01",
            "question": "What is the expense limit?",
            "relevant_doc_ids": ["POL-TE-002"],
            "relevant_section_headings": ["2. Expense Reimbursement Schedule"],
            "is_unanswerable": False,
        }

        # Mock retrieved chunks: rank 1 is non-relevant, rank 2 is relevant
        mock_retrieved = [
            {"chunk_id": "c1", "doc_id": "POL-RW-001", "section_heading": "Core Hours"},
            {"chunk_id": "c2", "doc_id": "POL-TE-002", "section_heading": "2. Expense Reimbursement Schedule"},
            {"chunk_id": "c3", "doc_id": "POL-SEC-004", "section_heading": "Passwords"},
        ]

        res = self.harness.evaluate_retrieval(q_item, mock_retrieved)
        self.assertEqual(res.qid, "TEST-01")
        # Relevant item is at rank 2: RR = 1/2 = 0.5
        self.assertEqual(res.reciprocal_rank, 0.5)
        self.assertEqual(res.hit_at_k, 1)
        self.assertGreater(res.recall_at_k, 0.0)

    def test_missing_and_malformed_fields_handling(self):
        """Harness handles missing qid, missing docs, and malformed entries gracefully."""
        malformed_raw = [
            "not a dict",
            {"question": "How to claim expenses?"},  # Missing qid and relevant_doc_ids
            {"qid": "M-02", "question": "", "relevant_doc_ids": ["POL-TE-002"]},  # Empty question
            {"qid": "M-03", "question": "Valid query?", "relevant_doc_ids": ["POL-TE-002"]},
        ]

        questions = self.harness.load_questions(malformed_raw)
        # 3 dicts parsed (string skipped)
        self.assertEqual(len(questions), 3)

        # First dict auto-assigned a QID and flagged unanswerable due to missing relevant docs
        self.assertTrue(questions[0]["qid"].startswith("Q"))
        self.assertTrue(questions[0]["is_unanswerable"])

        # Second dict has empty question
        self.assertEqual(questions[1]["question"], "")

    def test_answerable_question_evaluation(self):
        """Answerable query correctly evaluated for retrieval, grounded answer, and citations."""
        q_item = {
            "qid": "ANS-01",
            "question": "What is the dinner meal reimbursement limit?",
            "relevant_doc_ids": ["POL-TE-002"],
            "relevant_section_headings": ["2. Expense Reimbursement Schedule"],
            "evidence": "Dinner reimbursement up to $50.00 daily with receipts.",
            "is_unanswerable": False,
        }

        res = self.harness.evaluate_single_question(q_item)

        self.assertEqual(res.qid, "ANS-01")
        self.assertFalse(res.is_unanswerable)
        self.assertEqual(res.retrieval.hit_at_k, 1)
        self.assertGreater(res.retrieval.recall_at_k, 0.0)

        # Generation evaluation
        self.assertEqual(res.generation.answer_status, "answered")
        self.assertFalse(res.generation.is_refusal)
        self.assertTrue(res.generation.valid_citation)
        self.assertIn("POL-TE-002", res.generation.cited_doc_ids)
        self.assertGreater(res.generation.evidence_coverage, 0.0)

    def test_unanswerable_question_refusal_evaluation(self):
        """Unanswerable query evaluates refusal accuracy, zero citations, and HR Help Desk routing."""
        q_item = {
            "qid": "UNANS-01",
            "question": "Can I bring my pet iguana and parrot to work on casual Fridays?",
            "relevant_doc_ids": [],
            "relevant_section_headings": [],
            "evidence": "",
            "is_unanswerable": True,
        }

        res = self.harness.evaluate_single_question(q_item)

        self.assertEqual(res.qid, "UNANS-01")
        self.assertTrue(res.is_unanswerable)

        # Retrieval should reflect unanswerable
        self.assertTrue(res.retrieval.is_unanswerable)
        self.assertEqual(res.retrieval.recall_at_k, 0.0)

        # Generation should reflect safe refusal
        self.assertTrue(res.generation.is_refusal)
        self.assertTrue(res.generation.refusal_correct)
        self.assertTrue(res.generation.hr_routing_compliant)
        self.assertEqual(len(res.generation.cited_doc_ids), 0)
        self.assertTrue(res.generation.valid_citation)  # 0 citations is valid for refusal

    def test_citation_matching_and_hallucination_detection(self):
        """Harness detects when cited documents mismatch gold relevant documents."""
        q_item = {
            "qid": "CITE-01",
            "question": "Sample question?",
            "relevant_doc_ids": ["POL-TE-002"],
            "is_unanswerable": False,
        }

        # Case 1: Matching citation
        mock_ans_valid = PolicyAnswer(
            question="Sample question?",
            answer="Answer text",
            citations=[
                PolicyCitation(doc_id="POL-TE-002", document_title="Expense Policy", section_heading="Schedule", version="1.5")
            ],
            status="answered",
            is_refusal=False,
        )
        gen_res_valid = self.harness.evaluate_generation(q_item, mock_ans_valid)
        self.assertTrue(gen_res_valid.valid_citation)

        # Case 2: Hallucinated / wrong document citation
        mock_ans_invalid = PolicyAnswer(
            question="Sample question?",
            answer="Answer text",
            citations=[
                PolicyCitation(doc_id="POL-SEC-999", document_title="Fake Policy", section_heading="Schedule", version="1.0")
            ],
            status="answered",
            is_refusal=False,
        )
        gen_res_invalid = self.harness.evaluate_generation(q_item, mock_ans_invalid)
        self.assertFalse(gen_res_invalid.valid_citation)

    def test_unlabeled_answerable_question_citation_validation(self):
        """Harness validates citations for answerable questions that lack gold source doc labels."""
        q_item_unlabeled = {
            "qid": "UNLBL-01",
            "question": "What is the dinner reimbursement limit under company policy?",
            "relevant_doc_ids": [],
            "relevant_section_headings": [],
            "is_unanswerable": False,
        }

        # Case 1: Valid active policy and real section in corpus -> valid_citation True
        ans_valid = PolicyAnswer(
            question=q_item_unlabeled["question"],
            answer="Dinner reimbursement is $50.00 daily.",
            citations=[
                PolicyCitation(doc_id="POL-TE-002", document_title="Travel and Expense Policy", section_heading="2. Expense Reimbursement Schedule", version="1.5")
            ],
            status="answered",
            is_refusal=False,
        )
        res_valid = self.harness.evaluate_generation(q_item_unlabeled, ans_valid)
        self.assertTrue(res_valid.valid_citation)

        # Case 2: Hallucinated / nonexistent policy ID -> valid_citation False
        ans_fake_doc = PolicyAnswer(
            question=q_item_unlabeled["question"],
            answer="Dinner limit applies.",
            citations=[
                PolicyCitation(doc_id="POL-FAKE-999", document_title="Fake Policy", section_heading="2. Expense Reimbursement Schedule", version="1.0")
            ],
            status="answered",
            is_refusal=False,
        )
        res_fake_doc = self.harness.evaluate_generation(q_item_unlabeled, ans_fake_doc)
        self.assertFalse(res_fake_doc.valid_citation)

        # Case 3: Real policy but nonexistent section -> valid_citation False
        ans_fake_sec = PolicyAnswer(
            question=q_item_unlabeled["question"],
            answer="Dinner limit applies.",
            citations=[
                PolicyCitation(doc_id="POL-TE-002", document_title="Travel and Expense Policy", section_heading="99. Fake Section", version="1.5")
            ],
            status="answered",
            is_refusal=False,
        )
        res_fake_sec = self.harness.evaluate_generation(q_item_unlabeled, ans_fake_sec)
        self.assertFalse(res_fake_sec.valid_citation)

        # Case 4: Real policy but superseded version cited -> valid_citation False
        ans_superseded = PolicyAnswer(
            question=q_item_unlabeled["question"],
            answer="Dinner limit applies.",
            citations=[
                PolicyCitation(doc_id="POL-TE-002", document_title="Travel and Expense Policy", section_heading="2. Expense Reimbursement Schedule", version="1.0")
            ],
            status="answered",
            is_refusal=False,
        )
        res_superseded = self.harness.evaluate_generation(q_item_unlabeled, ans_superseded)
        self.assertFalse(res_superseded.valid_citation)

    def test_benchmark_syn_q08_valid_citation(self):
        """Regression test: SYN-Q08 from synthetic benchmark achieves valid_citation = True."""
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

        benchmark_csv = Path("data/sample/synthetic_eval_benchmark.csv")
        questions = harness.load_questions(benchmark_csv)
        q08 = next((q for q in questions if q["qid"] == "SYN-Q08"), None)
        self.assertIsNotNone(q08)

        res = harness.evaluate_single_question(q08)
        self.assertEqual(res.qid, "SYN-Q08")
        self.assertEqual(res.generation.answer_status, "answered")
        self.assertTrue(res.generation.valid_citation)
        self.assertIn("POL-AL-001", res.generation.cited_doc_ids)
        self.assertFalse(res.generation.superseded_version_cited)

    def test_superseded_policy_version_detection(self):
        """Harness flags when an answer cites a superseded policy version."""
        q_item = {
            "qid": "VERS-01",
            "question": "What is the annual leave policy?",
            "relevant_doc_ids": ["POL-TE-002"],
            "is_unanswerable": False,
        }

        # Travel policy active version in register is 1.5. Citing version 1.0 is superseded.
        mock_ans_superseded = PolicyAnswer(
            question="What is the annual leave policy?",
            answer="Outdated travel rules.",
            citations=[
                PolicyCitation(doc_id="POL-TE-002", document_title="Travel Policy", section_heading="Schedule", version="1.0")
            ],
            status="answered",
            is_refusal=False,
        )
        res = self.harness.evaluate_generation(q_item, mock_ans_superseded)
        self.assertTrue(res.superseded_version_cited)

    def test_evaluation_report_generation_and_serialization(self):
        """Complete evaluation run produces valid EvaluationReport that serializes to JSON cleanly."""
        small_eval_set = [
            {
                "qid": "S-01",
                "question": "What is the dinner meal reimbursement limit?",
                "relevant_doc_ids": ["POL-TE-002"],
                "relevant_section_headings": ["2. Expense Reimbursement Schedule"],
                "evidence": "Dinner up to $50.00 per day with receipts.",
                "is_unanswerable": False,
            },
            {
                "qid": "S-02",
                "question": "Can I bring my pet iguana and parrot to work on casual Fridays?",
                "relevant_doc_ids": [],
                "is_unanswerable": True,
            },
        ]

        report = self.harness.run_evaluation(small_eval_set)
        self.assertIsInstance(report, EvaluationReport)

        # Validate summary blocks
        ret_sum = report.retrieval_summary
        gen_sum = report.generation_summary
        ref_sum = report.refusal_summary

        self.assertEqual(ret_sum["total_evaluated"], 1)
        self.assertGreater(ret_sum["mean_recall_at_k"], 0.0)

        self.assertEqual(gen_sum["total_answerable_questions"], 1)
        self.assertEqual(gen_sum["answered_count"], 1)

        self.assertEqual(ref_sum["total_unanswerable_questions"], 1)
        self.assertEqual(ref_sum["correct_refusals"], 1)
        self.assertEqual(ref_sum["refusal_accuracy"], 1.0)
        self.assertEqual(ref_sum["hallucinated_citations_count"], 0)

        # Test JSON serialization
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "test_report.json"
            saved_path = report.save_json(out_file)
            self.assertTrue(saved_path.is_file())

            with open(saved_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)

            self.assertIn("metadata", loaded)
            self.assertIn("retrieval_summary", loaded)
            self.assertIn("generation_summary", loaded)
            self.assertIn("refusal_summary", loaded)
            self.assertEqual(len(loaded["per_question_results"]), 2)


if __name__ == "__main__":
    unittest.main()
