"""
Unit tests for the BM25 Retriever module (src/retrieval/bm25_retriever.py).

Tests:
- Empty query handling.
- Empty chunk collection handling.
- Exact keyword matches and high scoring.
- Repeated terms and frequency handling.
- Punctuation, capitalization, and alphanumeric tokenization.
- Correct ranking order (highest score first).
- Top-k truncation behavior.
- Metadata preservation without mutating originals.
- Invalid parameter validation (negative k1, invalid b, top_k <= 0).
- Deterministic ordering with chunk ID tie-breakers.
"""

import unittest
from src.retrieval.bm25_retriever import BM25Retriever, simple_tokenize


class TestBM25Retriever(unittest.TestCase):
    """Test suite for BM25Retriever."""

    def setUp(self):
        self.sample_chunks = [
            {
                "chunk_id": "c1",
                "doc_id": "POL-01",
                "document_title": "Annual Leave",
                "section_heading": "Carryover Rules",
                "chunk_text": "Employees may carry forward a maximum of 5 unused annual leave days into the next calendar year.",
            },
            {
                "chunk_id": "c2",
                "doc_id": "POL-02",
                "document_title": "Sick Leave",
                "section_heading": "Medical Certification",
                "chunk_text": "A certified medical certificate is required for sick leave absences exceeding three consecutive working days.",
            },
            {
                "chunk_id": "c3",
                "doc_id": "POL-03",
                "document_title": "Leave Approval",
                "section_heading": "Manager Approval",
                "chunk_text": "Requests for leave exceeding five days require direct manager approval at least two weeks in advance.",
            },
        ]

    def test_simple_tokenize(self):
        """Tokenize removes punctuation, converts to lowercase, and preserves alphanumeric tokens."""
        text = "Medical certificate (e.g., doctor's note) required for 3+ days!"
        tokens = simple_tokenize(text)
        expected = ["medical", "certificate", "e", "g", "doctor's", "note", "required", "for", "3", "days"]
        self.assertEqual(tokens, expected)

    def test_simple_tokenize_empty_and_non_string(self):
        """Empty or non-string text returns empty list."""
        self.assertEqual(simple_tokenize(""), [])
        self.assertEqual(simple_tokenize("   "), [])
        self.assertEqual(simple_tokenize(None), [])

    def test_init_invalid_parameters_raises(self):
        """Negative k1 or out-of-range b raises ValueError."""
        with self.assertRaises(ValueError):
            BM25Retriever(k1=-1.0)
        with self.assertRaises(ValueError):
            BM25Retriever(b=-0.1)
        with self.assertRaises(ValueError):
            BM25Retriever(b=1.5)

    def test_empty_chunk_collection(self):
        """Searching an empty BM25 index returns empty list."""
        retriever = BM25Retriever([])
        self.assertEqual(retriever.total_chunks, 0)
        results = retriever.search("annual leave", top_k=3)
        self.assertEqual(results, [])

    def test_empty_query_returns_empty(self):
        """Empty or whitespace-only query returns empty list without error."""
        retriever = BM25Retriever(self.sample_chunks)
        self.assertEqual(retriever.search(""), [])
        self.assertEqual(retriever.search("   "), [])
        self.assertEqual(retriever.search("!@#$%^"), [])

    def test_exact_keyword_match_ranking(self):
        """Query matching specific keywords ranks relevant chunk first with positive score."""
        retriever = BM25Retriever(self.sample_chunks)
        results = retriever.search("medical certificate sick leave", top_k=2)

        self.assertGreater(len(results), 0)
        top1 = results[0]
        self.assertEqual(top1["chunk_id"], "c2")
        self.assertEqual(top1["rank"], 1)
        self.assertGreater(top1["score"], 0.0)
        self.assertEqual(top1["metadata"]["section_heading"], "Medical Certification")

    def test_punctuation_and_case_insensitivity(self):
        """Query casing and punctuation should match identical tokens."""
        retriever = BM25Retriever(self.sample_chunks)
        results1 = retriever.search("CARRY FORWARD", top_k=1)
        results2 = retriever.search("carry-forward?!", top_k=1)

        self.assertEqual(len(results1), 1)
        self.assertEqual(len(results2), 1)
        self.assertEqual(results1[0]["chunk_id"], "c1")
        self.assertEqual(results2[0]["chunk_id"], "c1")
        self.assertAlmostEqual(results1[0]["score"], results2[0]["score"], places=3)

    def test_repeated_terms_handling(self):
        """Queries with repeated terms do not cause errors or invalid scores."""
        retriever = BM25Retriever(self.sample_chunks)
        results_single = retriever.search("leave approval", top_k=3)
        results_repeated = retriever.search("leave leave leave approval approval", top_k=3)

        self.assertEqual(len(results_repeated), 3)
        # c3 contains both 'leave' and 'approval'
        self.assertEqual(results_repeated[0]["chunk_id"], "c3")

    def test_top_k_truncation(self):
        """Results must respect requested top_k."""
        retriever = BM25Retriever(self.sample_chunks)
        results_1 = retriever.search("leave", top_k=1)
        results_2 = retriever.search("leave", top_k=2)
        results_10 = retriever.search("leave", top_k=10)

        self.assertEqual(len(results_1), 1)
        self.assertEqual(len(results_2), 2)
        self.assertEqual(len(results_10), 3)  # Only 3 total chunks exist

    def test_metadata_preservation_and_immutability(self):
        """Original chunk dictionary is preserved and not mutated."""
        original = dict(self.sample_chunks[0])
        retriever = BM25Retriever(self.sample_chunks)
        results = retriever.search("carry forward", top_k=1)

        self.assertEqual(results[0]["metadata"]["document_title"], "Annual Leave")
        # Mutate result metadata and ensure original remains unaffected
        results[0]["metadata"]["document_title"] = "MUTATED"
        self.assertEqual(self.sample_chunks[0]["document_title"], original["document_title"])

    def test_invalid_search_parameters_raise(self):
        """Invalid query type or invalid top_k must raise ValueError."""
        retriever = BM25Retriever(self.sample_chunks)
        with self.assertRaises(ValueError):
            retriever.search(12345)
        with self.assertRaises(ValueError):
            retriever.search("valid query", top_k=0)
        with self.assertRaises(ValueError):
            retriever.search("valid query", top_k=-3)

    def test_deterministic_tie_breaking(self):
        """Identical score chunks are deterministically sorted by chunk_id."""
        tied_chunks = [
            {"chunk_id": "chunk_Z", "chunk_text": "common phrase test"},
            {"chunk_id": "chunk_A", "chunk_text": "common phrase test"},
            {"chunk_id": "chunk_M", "chunk_text": "common phrase test"},
        ]
        retriever = BM25Retriever(tied_chunks)
        results = retriever.search("common phrase", top_k=3)

        retrieved_ids = [r["chunk_id"] for r in results]
        self.assertEqual(retrieved_ids, ["chunk_A", "chunk_M", "chunk_Z"])


if __name__ == "__main__":
    unittest.main()
