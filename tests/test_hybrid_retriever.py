"""
Unit tests for the Hybrid Retriever & Reciprocal Rank Fusion (RRF) module
(src/retrieval/hybrid_retriever.py).

Tests:
- RRF score calculation formula correctness (1 / (k + rank)).
- Fusion of dense and BM25 ranked candidate lists.
- Chunk deduplication and preservation of stable chunk IDs.
- Results returned by only one retriever (isolated in dense or isolated in BM25).
- Empty result list from one or both retrievers.
- Empty query handling in HybridRetriever.
- Configurable RRF constant k and top_k.
- Invalid parameter validation (k <= 0, top_k <= 0, candidate_k <= 0).
- Deterministic ordering with chunk_id tie-breaker.
- End-to-end integration with mock FAISSVectorStore and BM25Retriever.
"""

import unittest
import numpy as np

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_store import create_vector_store
from src.retrieval.hybrid_retriever import (
    reciprocal_rank_fusion,
    HybridRetriever,
)


class MockSentenceTransformer:
    """Mock embedding model producing deterministic float embeddings."""

    def __init__(self, dimension: int = 4):
        self.dim = dimension

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences, **kwargs):
        if isinstance(sentences, str):
            sentences = [sentences]
        n = len(sentences)
        # Seeded deterministic vectors
        rng = np.random.default_rng(seed=123)
        return rng.standard_normal((n, self.dim)).astype(np.float32)


class TestHybridRetriever(unittest.TestCase):
    """Test suite for RRF algorithm and HybridRetriever."""

    def setUp(self):
        self.mock_model = MockSentenceTransformer(dimension=4)

        self.sample_chunks = [
            {
                "chunk_id": "chunk_A",
                "document_title": "Annual Leave",
                "section_heading": "Eligibility",
                "chunk_text": "Employees accrue 20 annual leave days per year.",
            },
            {
                "chunk_id": "chunk_B",
                "document_title": "Sick Leave",
                "section_heading": "Certification",
                "chunk_text": "A medical certificate is mandatory after 3 days of sick absence.",
            },
            {
                "chunk_id": "chunk_C",
                "document_title": "Leave Approval",
                "section_heading": "Submission",
                "chunk_text": "Manager approval is needed two weeks before planned leave.",
            },
        ]

    def test_rrf_formula_calculation(self):
        """Verify RRF formula: sum(1 / (k + rank))."""
        dense_list = [
            {"chunk_id": "c1", "rank": 1, "score": 0.95},
            {"chunk_id": "c2", "rank": 2, "score": 0.80},
        ]
        bm25_list = [
            {"chunk_id": "c2", "rank": 1, "score": 5.2},
            {"chunk_id": "c1", "rank": 2, "score": 3.1},
        ]

        k = 60
        # Expected scores:
        # c1: (1 / (60 + 1)) + (1 / (60 + 2)) = 1/61 + 1/62 = 0.0163934 + 0.0161290 = 0.032522
        # c2: (1 / (60 + 2)) + (1 / (60 + 1)) = 1/62 + 1/61 = 0.032522 (Tied!)
        # Tie breaker: c1 comes before c2 alphabetically
        fused = reciprocal_rank_fusion(
            ranked_lists=[dense_list, bm25_list],
            retriever_names=["dense", "bm25"],
            k=k,
            top_k=2,
        )

        self.assertEqual(len(fused), 2)
        self.assertEqual(fused[0]["chunk_id"], "c1")
        self.assertEqual(fused[1]["chunk_id"], "c2")
        self.assertAlmostEqual(fused[0]["rrf_score"], 0.032522, places=5)
        self.assertAlmostEqual(fused[1]["rrf_score"], 0.032522, places=5)

    def test_rrf_unmatched_chunks(self):
        """Chunk present in only one retriever still gets scored accurately and preserves metadata."""
        dense_list = [{"chunk_id": "c_dense_only", "rank": 1, "score": 0.9, "metadata": {"meta": "val1"}}]
        bm25_list = [{"chunk_id": "c_bm25_only", "rank": 1, "score": 4.0, "metadata": {"meta": "val2"}}]

        fused = reciprocal_rank_fusion(
            ranked_lists=[dense_list, bm25_list],
            retriever_names=["dense", "bm25"],
            k=60,
            top_k=2,
        )

        self.assertEqual(len(fused), 2)
        # Both have score 1/(60+1) = 0.016393
        # Tie breaker: c_bm25_only precedes c_dense_only
        self.assertEqual(fused[0]["chunk_id"], "c_bm25_only")
        self.assertEqual(fused[0]["bm25_rank"], 1)
        self.assertIsNone(fused[0]["dense_rank"])
        self.assertEqual(fused[0]["metadata"]["meta"], "val2")

        self.assertEqual(fused[1]["chunk_id"], "c_dense_only")
        self.assertEqual(fused[1]["dense_rank"], 1)
        self.assertIsNone(fused[1]["bm25_rank"])
        self.assertEqual(fused[1]["metadata"]["meta"], "val1")

    def test_rrf_one_empty_list(self):
        """If one retriever returns no candidates, the other retriever's candidates are returned."""
        dense_list = [{"chunk_id": "c1", "rank": 1, "score": 0.85, "metadata": {}}]
        bm25_list = []

        fused = reciprocal_rank_fusion(
            ranked_lists=[dense_list, bm25_list],
            retriever_names=["dense", "bm25"],
            k=60,
            top_k=5,
        )

        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["chunk_id"], "c1")
        self.assertEqual(fused[0]["dense_rank"], 1)
        self.assertIsNone(fused[0]["bm25_rank"])

    def test_rrf_both_empty_lists(self):
        """If all candidate lists are empty, returns empty list."""
        fused = reciprocal_rank_fusion(ranked_lists=[[], []], k=60, top_k=5)
        self.assertEqual(fused, [])

    def test_rrf_invalid_parameters_raise(self):
        """Invalid k, top_k, or invalid list types raise ValueError."""
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion("not a list")
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[{"chunk_id": "c1"}]], k=0)
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([[{"chunk_id": "c1"}]], top_k=-1)
        with self.assertRaises(ValueError):
            # Mismatched retriever_names
            reciprocal_rank_fusion([[{"chunk_id": "c1"}]], retriever_names=["r1", "r2"])

    def test_hybrid_retriever_initialization_validation(self):
        """HybridRetriever requires all components to be present."""
        bm25 = BM25Retriever(self.sample_chunks)
        # Create a mock vector store
        dummy_vecs = np.eye(3, 4, dtype=np.float32)
        vstore = create_vector_store(dummy_vecs, metadata=self.sample_chunks)

        with self.assertRaises(ValueError):
            HybridRetriever(None, bm25, self.mock_model)
        with self.assertRaises(ValueError):
            HybridRetriever(vstore, None, self.mock_model)
        with self.assertRaises(ValueError):
            HybridRetriever(vstore, bm25, None)
        with self.assertRaises(ValueError):
            HybridRetriever(vstore, bm25, self.mock_model, rrf_k=-10)

    def test_hybrid_retriever_search_empty_query(self):
        """Empty or whitespace query safely returns empty list."""
        bm25 = BM25Retriever(self.sample_chunks)
        dummy_vecs = np.eye(3, 4, dtype=np.float32)
        vstore = create_vector_store(dummy_vecs, metadata=self.sample_chunks)

        hybrid = HybridRetriever(vstore, bm25, self.mock_model)
        self.assertEqual(hybrid.search(""), [])
        self.assertEqual(hybrid.search("   "), [])

    def test_hybrid_retriever_end_to_end_search(self):
        """End-to-end hybrid search merges dense and sparse results with full telemetry."""
        bm25 = BM25Retriever(self.sample_chunks)
        dummy_vecs = np.eye(3, 4, dtype=np.float32)
        chunk_ids = [c["chunk_id"] for c in self.sample_chunks]
        vstore = create_vector_store(
            dummy_vecs,
            metadata=self.sample_chunks,
            chunk_ids=chunk_ids,
            normalize=True,
        )

        hybrid = HybridRetriever(vstore, bm25, self.mock_model, rrf_k=60)
        results = hybrid.search("medical certificate", top_k=2, candidate_k=3)

        self.assertEqual(len(results), 2)
        top1 = results[0]
        self.assertIn("chunk_id", top1)
        self.assertIn("rrf_score", top1)
        self.assertIn("rank", top1)
        self.assertEqual(top1["rank"], 1)
        self.assertIn("metadata", top1)
        self.assertGreater(top1["rrf_score"], 0.0)


if __name__ == "__main__":
    unittest.main()
