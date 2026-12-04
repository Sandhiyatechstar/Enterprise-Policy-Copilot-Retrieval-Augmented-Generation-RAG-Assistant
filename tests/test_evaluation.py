"""
Unit tests for the Retrieval Evaluation module (src/retrieval/evaluation.py).

Tests:
- Recall@k with all relevant chunks retrieved (1.0).
- Recall@k with some relevant chunks retrieved (e.g. 0.5).
- Recall@k with no relevant chunks retrieved (0.0).
- MRR with first relevant result at rank 1 (1.0).
- MRR with first relevant result at a later rank (e.g. rank 2 -> 0.5, rank 3 -> 0.3333).
- MRR with no relevant results (0.0).
- Hit@k success (1) and failure (0).
- Precision@k calculation with exact and partial hits.
- Fewer than k retrieved results (missing positions treated as non-relevant).
- Empty retrieval lists.
- Empty relevance labels (unanswerable handling).
- Invalid k parameter validation (k <= 0 raises ValueError).
- Multiple-question aggregate dataset evaluation.
- Deterministic calculation and input immutability.
"""

import unittest
from src.retrieval.evaluation import (
    compute_recall_at_k,
    compute_reciprocal_rank,
    compute_hit_at_k,
    compute_precision_at_k,
    evaluate_question,
    evaluate_dataset,
)


class TestEvaluationModule(unittest.TestCase):
    """Test suite for retrieval evaluation metrics."""

    def test_recall_at_k_all_retrieved(self):
        """All relevant items retrieved in top-k yields Recall@k = 1.0."""
        retrieved = ["c1", "c2", "c3", "c4", "c5"]
        relevant = ["c1", "c3"]
        self.assertEqual(compute_recall_at_k(retrieved, relevant, k=5), 1.0)
        self.assertEqual(compute_recall_at_k(retrieved, relevant, k=3), 1.0)

    def test_recall_at_k_partial_retrieved(self):
        """1 of 2 relevant items in top-2 yields Recall@2 = 0.5."""
        retrieved = ["c1", "c9", "c3", "c4"]
        relevant = ["c1", "c3"]
        self.assertEqual(compute_recall_at_k(retrieved, relevant, k=2), 0.5)

    def test_recall_at_k_none_retrieved(self):
        """0 relevant items in top-k yields Recall@k = 0.0."""
        retrieved = ["c8", "c9", "c10"]
        relevant = ["c1", "c2"]
        self.assertEqual(compute_recall_at_k(retrieved, relevant, k=3), 0.0)

    def test_reciprocal_rank_first_rank(self):
        """First relevant item at rank 1 yields RR = 1.0."""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1"]
        self.assertEqual(compute_reciprocal_rank(retrieved, relevant), 1.0)

    def test_reciprocal_rank_later_ranks(self):
        """First relevant item at rank 2 yields 0.5; at rank 4 yields 0.25."""
        retrieved = ["c9", "c1", "c8", "c2"]
        relevant = ["c1", "c2"]
        self.assertEqual(compute_reciprocal_rank(retrieved, relevant), 0.5)

        retrieved_rank4 = ["c9", "c8", "c7", "c2"]
        self.assertEqual(compute_reciprocal_rank(retrieved_rank4, ["c2"]), 0.25)

    def test_reciprocal_rank_no_relevant_found(self):
        """No relevant item found yields RR = 0.0."""
        retrieved = ["c8", "c9"]
        relevant = ["c1"]
        self.assertEqual(compute_reciprocal_rank(retrieved, relevant), 0.0)

    def test_hit_at_k_success_and_failure(self):
        """Hit@k is 1 if any relevant item is in top-k, else 0."""
        retrieved = ["c9", "c1", "c8"]
        relevant = ["c1"]
        self.assertEqual(compute_hit_at_k(retrieved, relevant, k=2), 1)
        self.assertEqual(compute_hit_at_k(retrieved, relevant, k=1), 0)

    def test_precision_at_k(self):
        """Precision@k computes hits / k."""
        retrieved = ["c1", "c2", "c9", "c10", "c11"]
        relevant = ["c1", "c2", "c3"]
        # In top 5, 2 are relevant -> 2 / 5 = 0.4
        self.assertEqual(compute_precision_at_k(retrieved, relevant, k=5), 0.4)

    def test_fewer_than_k_retrieved(self):
        """When fewer than k items are retrieved, denominator remains k."""
        retrieved = ["c1"]  # 1 item retrieved, k=5
        relevant = ["c1"]
        self.assertEqual(compute_precision_at_k(retrieved, relevant, k=5), 0.2)
        self.assertEqual(compute_recall_at_k(retrieved, relevant, k=5), 1.0)

    def test_empty_retrieved_list(self):
        """Empty retrieved list safely returns 0.0 for all metrics."""
        self.assertEqual(compute_recall_at_k([], ["c1"], k=5), 0.0)
        self.assertEqual(compute_reciprocal_rank([], ["c1"]), 0.0)
        self.assertEqual(compute_hit_at_k([], ["c1"], k=5), 0)
        self.assertEqual(compute_precision_at_k([], ["c1"], k=5), 0.0)

    def test_empty_relevant_ids_raises(self):
        """Computing individual metrics on an empty relevant set raises ValueError."""
        with self.assertRaises(ValueError):
            compute_recall_at_k(["c1"], [], k=5)
        with self.assertRaises(ValueError):
            compute_reciprocal_rank(["c1"], [])
        with self.assertRaises(ValueError):
            compute_hit_at_k(["c1"], [], k=5)
        with self.assertRaises(ValueError):
            compute_precision_at_k(["c1"], [], k=5)

    def test_invalid_k_raises(self):
        """k <= 0 raises ValueError."""
        with self.assertRaises(ValueError):
            compute_recall_at_k(["c1"], ["c1"], k=0)
        with self.assertRaises(ValueError):
            compute_hit_at_k(["c1"], ["c1"], k=-2)
        with self.assertRaises(ValueError):
            compute_precision_at_k(["c1"], ["c1"], k=-1)

    def test_evaluate_question_unanswerable_handling(self):
        """evaluate_question marks empty relevant set as is_unanswerable=True."""
        res = evaluate_question(["c1", "c2"], [], k=5)
        self.assertTrue(res["is_unanswerable"])
        self.assertEqual(res["recall_at_k"], 0.0)
        self.assertEqual(res["reciprocal_rank"], 0.0)

    def test_evaluate_dataset_aggregate_and_per_question(self):
        """evaluate_dataset computes exact aggregates across multiple questions."""
        items = [
            # Q1: Rank 1 hit -> Recall@2=1.0, RR=1.0, Hit@2=1, Prec@2=0.5
            {"qid": "Q1", "retrieved_ids": ["c1", "c9"], "relevant_ids": ["c1"]},
            # Q2: Rank 2 hit -> Recall@2=1.0, RR=0.5, Hit@2=1, Prec@2=0.5
            {"qid": "Q2", "retrieved_ids": ["c9", "c2"], "relevant_ids": ["c2"]},
            # Q3: Miss -> Recall@2=0.0, RR=0.0, Hit@2=0, Prec@2=0.0
            {"qid": "Q3", "retrieved_ids": ["c9", "c8"], "relevant_ids": ["c3"]},
            # Q4: Unanswerable (empty relevant)
            {"qid": "Q4", "retrieved_ids": ["c1"], "relevant_ids": []},
        ]

        eval_res = evaluate_dataset(items, k=2)
        agg = eval_res["aggregate"]

        self.assertEqual(agg["total_questions"], 4)
        self.assertEqual(agg["answerable_questions"], 3)
        self.assertEqual(agg["unanswerable_questions"], 1)

        # Expected averages across 3 answerable questions:
        # Recall: (1.0 + 1.0 + 0.0) / 3 = 0.6667
        # MRR:    (1.0 + 0.5 + 0.0) / 3 = 0.5000
        # Hit:    (1 + 1 + 0) / 3 = 0.6667
        # Prec:   (0.5 + 0.5 + 0.0) / 3 = 0.3333
        self.assertAlmostEqual(agg["mean_recall_at_k"], 0.6667, places=4)
        self.assertAlmostEqual(agg["mrr"], 0.5000, places=4)
        self.assertAlmostEqual(agg["mean_hit_at_k"], 0.6667, places=4)
        self.assertAlmostEqual(agg["mean_precision_at_k"], 0.3333, places=4)

    def test_input_immutability(self):
        """Input lists are not mutated during evaluation."""
        retrieved = ["c1", "c2", "c3"]
        relevant = ["c1"]
        retrieved_copy = list(retrieved)
        relevant_copy = list(relevant)

        evaluate_question(retrieved, relevant, k=2)
        self.assertEqual(retrieved, retrieved_copy)
        self.assertEqual(relevant, relevant_copy)


if __name__ == "__main__":
    unittest.main()
