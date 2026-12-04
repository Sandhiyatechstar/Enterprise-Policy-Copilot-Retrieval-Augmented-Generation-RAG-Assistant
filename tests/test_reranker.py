"""
Unit tests for the Cross-Encoder Re-ranking module (src/retrieval/reranker.py).

Tests:
- Empty query handling.
- Empty candidate list handling.
- Correct query-chunk pair construction.
- Relevance score assignment and descending sort order.
- Top-k truncation behavior.
- Preservation of original metadata and Stage 6 retrieval fields (rrf_score, dense_rank, etc.).
- Input immutability (original candidate dictionaries are not modified).
- Deterministic tie-breaking using chunk_id.
- Invalid parameter validation (batch_size <= 0, top_k <= 0, etc.).
- Safety check against unauthorized downloads (FileNotFoundError raised when allow_download=False).
- Cache check helper (is_model_cached).
"""

import unittest
from typing import List, Tuple
import numpy as np

from src.retrieval.reranker import (
    is_model_cached,
    load_cross_encoder_model,
    CrossEncoderReranker,
)


class MockCrossEncoder:
    """Mock CrossEncoder producing deterministic synthetic predictions."""

    def __init__(self, score_map: dict = None):
        # Optional mapping of chunk_id or keyword to predetermined score
        self.score_map = score_map or {}
        self.recorded_pairs: List[Tuple[str, str]] = []

    def predict(self, pairs: List[Tuple[str, str]], batch_size: int = 16, **kwargs) -> np.ndarray:
        self.recorded_pairs = list(pairs)
        scores = []
        for q, c in pairs:
            # Deterministic scoring based on content keywords or string hash
            score = 0.5
            if "medical" in c.lower():
                score = 0.95
            elif "carry forward" in c.lower():
                score = 0.85
            elif "approval" in c.lower():
                score = 0.75
            scores.append(score)
        return np.array(scores, dtype=np.float32)


class TestRerankerModule(unittest.TestCase):
    """Test suite for CrossEncoderReranker."""

    def setUp(self):
        self.mock_model = MockCrossEncoder()
        self.sample_candidates = [
            {
                "rank": 1,
                "chunk_id": "chunk_approval",
                "rrf_score": 0.032,
                "dense_rank": 1,
                "bm25_rank": 2,
                "metadata": {
                    "document_title": "Leave Approval Policy",
                    "section_heading": "Manager Approval",
                    "chunk_text": "Requests for leave require manager approval two weeks in advance.",
                },
            },
            {
                "rank": 2,
                "chunk_id": "chunk_medical",
                "rrf_score": 0.031,
                "dense_rank": 2,
                "bm25_rank": 1,
                "metadata": {
                    "document_title": "Sick Leave Policy",
                    "section_heading": "Medical Certification",
                    "chunk_text": "A certified medical certificate is required for absences over 3 days.",
                },
            },
            {
                "rank": 3,
                "chunk_id": "chunk_carry",
                "rrf_score": 0.016,
                "dense_rank": 3,
                "bm25_rank": None,
                "metadata": {
                    "document_title": "Annual Leave Policy",
                    "section_heading": "Carryover Rules",
                    "chunk_text": "Employees may carry forward up to 5 days of unused leave.",
                },
            },
        ]

    def test_empty_query_returns_empty(self):
        """Empty or whitespace query safely returns empty list."""
        reranker = CrossEncoderReranker(model=self.mock_model)
        self.assertEqual(reranker.rerank("", self.sample_candidates), [])
        self.assertEqual(reranker.rerank("   ", self.sample_candidates), [])

    def test_empty_candidates_returns_empty(self):
        """Empty candidates sequence returns empty list."""
        reranker = CrossEncoderReranker(model=self.mock_model)
        self.assertEqual(reranker.rerank("valid query", []), [])

    def test_pair_construction_and_score_assignment(self):
        """Verify pairs are correctly constructed as (query, chunk_text) and scores attached."""
        reranker = CrossEncoderReranker(model=self.mock_model)
        query = "When do I need a medical certificate?"
        reranked = reranker.rerank(query, self.sample_candidates)

        # Check recorded pairs in mock
        self.assertEqual(len(self.mock_model.recorded_pairs), 3)
        self.assertEqual(self.mock_model.recorded_pairs[0][0], query)
        self.assertIn("manager approval", self.mock_model.recorded_pairs[0][1])

        # Verify chunk_medical received the highest score and was promoted to rank 1
        self.assertEqual(len(reranked), 3)
        top1 = reranked[0]
        self.assertEqual(top1["chunk_id"], "chunk_medical")
        self.assertEqual(top1["rerank_rank"], 1)
        self.assertAlmostEqual(top1["rerank_score"], 0.95, places=2)

    def test_preservation_of_stage_6_fields_and_metadata(self):
        """All Stage 6 fields (rrf_score, dense_rank, etc.) must remain untouched."""
        reranker = CrossEncoderReranker(model=self.mock_model)
        reranked = reranker.rerank("medical certificate", self.sample_candidates)

        for item in reranked:
            self.assertIn("rrf_score", item)
            self.assertIn("dense_rank", item)
            self.assertIn("bm25_rank", item)
            self.assertIn("metadata", item)
            self.assertIn("rerank_score", item)
            self.assertIn("rerank_rank", item)

    def test_input_immutability(self):
        """Input candidate dictionaries and metadata dictionaries must not be mutated."""
        orig_dict = dict(self.sample_candidates[0])
        reranker = CrossEncoderReranker(model=self.mock_model)
        reranked = reranker.rerank("query", self.sample_candidates)

        self.assertNotIn("rerank_score", self.sample_candidates[0])
        self.assertEqual(self.sample_candidates[0]["chunk_id"], orig_dict["chunk_id"])

    def test_top_k_truncation(self):
        """Top-k truncation restricts output length accurately."""
        reranker = CrossEncoderReranker(model=self.mock_model)
        res_1 = reranker.rerank("query", self.sample_candidates, top_k=1)
        res_2 = reranker.rerank("query", self.sample_candidates, top_k=2)
        res_10 = reranker.rerank("query", self.sample_candidates, top_k=10)

        self.assertEqual(len(res_1), 1)
        self.assertEqual(len(res_2), 2)
        self.assertEqual(len(res_10), 3)

    def test_deterministic_tie_breaking(self):
        """Tied rerank scores sort deterministically by chunk_id ascending."""
        class TiedMock:
            def predict(self, pairs, **kwargs):
                return np.array([0.5, 0.5, 0.5], dtype=np.float32)

        candidates = [
            {"chunk_id": "chunk_Z", "chunk_text": "sample text"},
            {"chunk_id": "chunk_A", "chunk_text": "sample text"},
            {"chunk_id": "chunk_M", "chunk_text": "sample text"},
        ]

        reranker = CrossEncoderReranker(model=TiedMock())
        results = reranker.rerank("query", candidates)

        retrieved_ids = [r["chunk_id"] for r in results]
        self.assertEqual(retrieved_ids, ["chunk_A", "chunk_M", "chunk_Z"])

    def test_invalid_parameters_raise(self):
        """Invalid types or non-positive batch_size / top_k raise ValueError."""
        with self.assertRaises(ValueError):
            CrossEncoderReranker(model=self.mock_model, batch_size=0)
        with self.assertRaises(ValueError):
            CrossEncoderReranker(model=self.mock_model, batch_size=-5)

        reranker = CrossEncoderReranker(model=self.mock_model)
        with self.assertRaises(ValueError):
            reranker.rerank(12345, self.sample_candidates)
        with self.assertRaises(ValueError):
            reranker.rerank("query", "not a list")
        with self.assertRaises(ValueError):
            reranker.rerank("query", self.sample_candidates, top_k=0)

    def test_candidate_missing_text_key_raises(self):
        """Candidate lacking chunk_text raises ValueError."""
        bad_candidates = [{"chunk_id": "c1", "bad_key": "some text"}]
        reranker = CrossEncoderReranker(model=self.mock_model)
        with self.assertRaises(ValueError):
            reranker.rerank("query", bad_candidates)

    def test_unauthorized_download_safety_enforced(self):
        """Loading a non-cached model with allow_download=False raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            load_cross_encoder_model(
                model_name="uncached-model/non-existent-12345",
                allow_download=False,
            )

    def test_is_model_cached_helper(self):
        """is_model_cached correctly inspects directories and names."""
        self.assertFalse(is_model_cached(""))
        self.assertFalse(is_model_cached(None))
        self.assertFalse(is_model_cached("non-existent-org/non-existent-repo-123"))


if __name__ == "__main__":
    unittest.main()
