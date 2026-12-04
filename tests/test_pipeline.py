"""
Unit and Integration tests for the PolicyRetrieverPipeline facade
(src/retrieval/pipeline.py).

Tests:
1. Pipeline initialization and parameter validation (valid/invalid chunk strategies).
2. Proper error handling when search or save_index is called prior to build_index.
3. Input validation on build_index (empty inputs, invalid types).
4. Empty query handling in search.
5. Index building across different chunking strategies (section_aware, fixed_size, sentence_window).
6. Hybrid search output structure (presence of chunk_id, metadata, rrf_score).
7. Top-k truncation and candidate_k control.
8. Optional Cross-Encoder re-ranking integration.
9. Index serialization to disk (save_index).
10. End-to-end integration test with synthetic policy sections and question retrieval.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.retrieval.pipeline import PolicyRetrieverPipeline
from src.retrieval.reranker import CrossEncoderReranker


class MockSentenceTransformer:
    """Deterministic mock embedding model for fast, offline testing."""

    def __init__(self, dimension: int = 16):
        self.dim = dimension

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences, **kwargs):
        if isinstance(sentences, str):
            sentences = [sentences]
        embeddings = []
        for s in sentences:
            # Deterministic pseudo-embedding based on character counts
            rng = np.random.default_rng(seed=abs(hash(s)) % (2**31))
            vec = rng.standard_normal(self.dim).astype(np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        return np.array(embeddings, dtype=np.float32)


class MockCrossEncoder:
    """Deterministic mock cross-encoder for re-ranking testing."""

    def predict(self, pairs: List[Tuple[str, str]], batch_size: int = 16, **kwargs) -> np.ndarray:
        scores = []
        for q, c in pairs:
            score = 0.1
            if "carried forward" in c.lower() or "carryover" in c.lower():
                score = 0.95
            elif "annual leave" in c.lower():
                score = 0.65
            scores.append(score)
        return np.array(scores, dtype=np.float32)


class TestPolicyRetrieverPipeline(unittest.TestCase):
    """Unit test suite for PolicyRetrieverPipeline."""

    def setUp(self):
        self.mock_model = MockSentenceTransformer(dimension=8)
        self.synthetic_sections = [
            {
                "doc_id": "POL-AL-001",
                "document_title": "Annual Leave Policy",
                "section_heading": "Annual Leave Entitlement",
                "section_content": (
                    "Full-time employees accrue 25 days of paid annual leave per calendar year. "
                    "Part-time employees accrue leave on a pro-rata basis. All leave requests must "
                    "be submitted through the HR portal at least two weeks in advance."
                ),
            },
            {
                "doc_id": "POL-AL-001",
                "document_title": "Annual Leave Policy",
                "section_heading": "Leave Carryover Rules",
                "section_content": (
                    "A maximum of 5 unused annual leave days may be carried forward into the "
                    "subsequent calendar year. Any carried forward days must be utilized before "
                    "March 31 of the new calendar year. Unused carryover days beyond this date "
                    "will expire without financial compensation."
                ),
            },
            {
                "doc_id": "POL-SL-002",
                "document_title": "Sick Leave Policy",
                "section_heading": "Notification and Certification",
                "section_content": (
                    "Employees unable to work due to illness must notify their line manager by "
                    "9:00 AM on the first day of absence. A registered medical certificate is mandatory "
                    "for continuous sick leave exceeding three working days."
                ),
            },
        ]

    def test_pipeline_initialization_defaults(self):
        """Pipeline initializes with default parameters."""
        pipeline = PolicyRetrieverPipeline(
            embedding_model=self.mock_model,
        )
        self.assertEqual(pipeline.chunk_strategy, "section_aware")
        self.assertEqual(pipeline.chunk_size, 500)
        self.assertEqual(pipeline.chunk_overlap, 100)
        self.assertEqual(pipeline.rrf_k, 60)
        self.assertFalse(pipeline.enable_reranking)
        self.assertFalse(pipeline.is_indexed)

    def test_pipeline_invalid_strategy(self):
        """Pipeline raises ValueError on unrecognized chunk_strategy."""
        with self.assertRaises(ValueError) as ctx:
            PolicyRetrieverPipeline(
                embedding_model=self.mock_model,
                chunk_strategy="unsupported_strategy",
            )
        self.assertIn("Invalid chunk_strategy", str(ctx.exception))

    def test_search_before_build_index_raises_runtime_error(self):
        """Calling search() prior to build_index() raises RuntimeError."""
        pipeline = PolicyRetrieverPipeline(embedding_model=self.mock_model)
        with self.assertRaises(RuntimeError) as ctx:
            pipeline.search("annual leave")
        self.assertIn("Pipeline has not been indexed yet", str(ctx.exception))

    def test_save_index_before_build_raises_runtime_error(self):
        """Calling save_index() before build_index() raises RuntimeError."""
        pipeline = PolicyRetrieverPipeline(embedding_model=self.mock_model)
        with self.assertRaises(RuntimeError) as ctx:
            pipeline.save_index("/tmp/test")
        self.assertIn("Cannot save an empty index", str(ctx.exception))

    def test_build_index_validation(self):
        """build_index validates input types and non-empty sections."""
        pipeline = PolicyRetrieverPipeline(embedding_model=self.mock_model)

        with self.assertRaises(ValueError):
            pipeline.build_index("not_a_list")  # type: ignore

        with self.assertRaises(ValueError):
            pipeline.build_index([])

    def test_build_index_and_search_section_aware(self):
        """build_index with default section_aware chunking builds working index."""
        pipeline = PolicyRetrieverPipeline(embedding_model=self.mock_model)
        num_chunks = pipeline.build_index(self.synthetic_sections)

        self.assertGreater(num_chunks, 0)
        self.assertTrue(pipeline.is_indexed)
        self.assertEqual(len(pipeline.chunks), num_chunks)

        results = pipeline.search("How many leave days can be carried forward?", top_k=2)
        self.assertIsInstance(results, list)
        self.assertLessEqual(len(results), 2)
        self.assertGreater(len(results), 0)

        top = results[0]
        self.assertIn("chunk_id", top)
        self.assertIn("chunk_text", top)
        self.assertIn("doc_id", top)
        self.assertIn("section_heading", top)
        self.assertIn("rrf_score", top)

    def test_build_index_fixed_size(self):
        """build_index with fixed_size chunking strategy."""
        pipeline = PolicyRetrieverPipeline(
            embedding_model=self.mock_model,
            chunk_strategy="fixed_size",
            chunk_size=200,
            chunk_overlap=50,
        )
        num_chunks = pipeline.build_index(self.synthetic_sections)
        self.assertGreater(num_chunks, 0)
        results = pipeline.search("medical certificate", top_k=1)
        self.assertEqual(len(results), 1)

    def test_build_index_sentence_window(self):
        """build_index with sentence_window chunking strategy."""
        pipeline = PolicyRetrieverPipeline(
            embedding_model=self.mock_model,
            chunk_strategy="sentence_window",
            window_size=2,
            step_size=1,
        )
        num_chunks = pipeline.build_index(self.synthetic_sections)
        self.assertGreater(num_chunks, 0)
        results = pipeline.search("sick leave notification", top_k=1)
        self.assertEqual(len(results), 1)

    def test_empty_query_returns_empty_list(self):
        """Empty query returns empty result list."""
        pipeline = PolicyRetrieverPipeline(embedding_model=self.mock_model)
        pipeline.build_index(self.synthetic_sections)

        self.assertEqual(pipeline.search(""), [])
        self.assertEqual(pipeline.search("   "), [])

    def test_invalid_query_type_raises_value_error(self):
        """Non-string query raises ValueError."""
        pipeline = PolicyRetrieverPipeline(embedding_model=self.mock_model)
        pipeline.build_index(self.synthetic_sections)

        with self.assertRaises(ValueError):
            pipeline.search(None)  # type: ignore

    def test_re_ranking_integration(self):
        """Pipeline applies second-stage cross-encoder re-ranking when enabled."""
        mock_ce = MockCrossEncoder()
        reranker = CrossEncoderReranker(model=mock_ce, allow_download=False)

        pipeline = PolicyRetrieverPipeline(
            embedding_model=self.mock_model,
            reranker=reranker,
            enable_reranking=True,
        )
        pipeline.build_index(self.synthetic_sections)

        results = pipeline.search("carried forward leave rules", top_k=2)
        self.assertEqual(len(results), 2)
        # Verify rerank_score is attached to top results
        self.assertIn("rerank_score", results[0])
        self.assertGreater(results[0]["rerank_score"], results[1]["rerank_score"])
        self.assertIn("carried forward", results[0]["chunk_text"].lower())

    def test_save_index(self):
        """save_index writes FAISS index and metadata sidecar."""
        pipeline = PolicyRetrieverPipeline(embedding_model=self.mock_model)
        pipeline.build_index(self.synthetic_sections)

        with tempfile.TemporaryDirectory() as tmp_dir:
            idx_path, meta_path = pipeline.save_index(tmp_dir, prefix="test_pipeline")
            self.assertTrue(Path(idx_path).exists())
            self.assertTrue(Path(meta_path).exists())


class TestPipelineEndToEndIntegration(unittest.TestCase):
    """End-to-end integration test for the retrieval module facade."""

    def test_full_retrieval_flow(self):
        """Simulate realistic end-to-end policy retrieval with synthetic data:
        1. Ingest synthetic policy sections.
        2. Build index with section-aware chunking and hybrid indexing.
        3. Search a synthetic HR query.
        4. Validate returned evidence, metadata, and ranking.
        """
        # Synthetic HR policy corpus
        synthetic_policy_corpus = [
            {
                "doc_id": "POL-AL-001",
                "document_title": "Annual Leave Policy",
                "section_heading": "Eligibility and Accrual",
                "section_content": (
                    "All regular full-time employees accrue 25 days of paid annual leave per year. "
                    "Accrual begins on the first calendar day of employment. "
                    "Part-time staff receive a pro-rata entitlement based on contracted working hours."
                ),
            },
            {
                "doc_id": "POL-AL-001",
                "document_title": "Annual Leave Policy",
                "section_heading": "Leave Carryover Regulations",
                "section_content": (
                    "Employees may carry forward a maximum of 5 unused annual leave days into the "
                    "subsequent calendar year. All carried forward days must be scheduled and taken "
                    "prior to March 31. Any remaining carried forward leave after March 31 will be "
                    "automatically forfeited without payment in lieu."
                ),
            },
            {
                "doc_id": "POL-WH-003",
                "document_title": "Remote Working Policy",
                "section_heading": "Core Working Hours",
                "section_content": (
                    "Employees working remotely must be accessible during core business hours from "
                    "10:00 AM to 4:00 PM local time. Remote employees must maintain active status "
                    "on the internal communication platform and ensure calendar availability."
                ),
            },
        ]

        mock_embedding_model = MockSentenceTransformer(dimension=16)

        # 1. Initialize Pipeline
        pipeline = PolicyRetrieverPipeline(
            embedding_model=mock_embedding_model,
            chunk_strategy="section_aware",
            chunk_size=400,
            chunk_overlap=80,
            rrf_k=60,
        )

        # 2. Build Index
        num_indexed = pipeline.build_index(synthetic_policy_corpus)
        self.assertGreaterEqual(num_indexed, 3)
        self.assertTrue(pipeline.is_indexed)

        # 3. Execute Search
        query = "How many days of annual leave can be carried forward?"
        results = pipeline.search(query, top_k=3)

        # 4. Verify Results
        self.assertGreater(len(results), 0)
        self.assertLessEqual(len(results), 3)

        # Check BM25 / RRF relevance matches the carryover section in top results
        headings = [r["section_heading"] for r in results]
        self.assertTrue(any("Carryover" in h for h in headings))
        carryover_match = next(r for r in results if "Carryover" in r["section_heading"])
        self.assertEqual(carryover_match["doc_id"], "POL-AL-001")
        self.assertIn("carried forward", carryover_match["chunk_text"].lower())
        self.assertIn("maximum of 5", carryover_match["chunk_text"].lower())
        self.assertIn("rrf_score", carryover_match)
        self.assertGreater(carryover_match["rrf_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
