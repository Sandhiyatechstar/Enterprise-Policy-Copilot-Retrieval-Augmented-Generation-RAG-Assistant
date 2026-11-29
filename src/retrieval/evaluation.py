"""
Retrieval Evaluation Module for Enterprise Policy Copilot.

Stage 8: Quantitative Evaluation Framework for RAG Retrieval Pipelines.

Metrics:
- Recall@k: Proportion of labeled relevant items retrieved in top-k positions.
    Recall@k = |Retrieved_k ∩ Relevant| / |Relevant|
- Mean Reciprocal Rank (MRR): Mean across questions of the reciprocal rank (1/rank)
    of the first relevant item retrieved. If no relevant item is in the retrieved
    results, the reciprocal rank for that question is 0.0.
- Hit@k: Binary indicator whether at least one relevant item is retrieved in top-k.
    Hit@k = 1 if |Retrieved_k ∩ Relevant| > 0 else 0
- Precision@k: Proportion of retrieved items in top-k that are relevant.
    Precision@k = |Retrieved_k ∩ Relevant| / k
    (If fewer than k results are returned, the denominator remains k, treating
    missing positions as non-relevant).

Special Conventions:
- Unanswerable Questions / Empty Relevant Sets: If a question has 0 labeled relevant
  items (|Relevant| == 0), calculating Recall@k would yield 0/0. Such questions are
  categorized as unanswerable and excluded from standard retrieval metrics, or reported
  separately in summary telemetry.
- Empty Retrieved Lists: If 0 items are retrieved for a question with relevant items,
  Recall@k = 0.0, MRR = 0.0, Hit@k = 0, Precision@k = 0.0.
- Deterministic, Zero-Mutation: Functions do not mutate inputs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Union


def compute_recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Union[Sequence[str], Set[str]],
    k: int = 5,
) -> float:
    """Compute Recall@k for a single question.

    Recall@k = |Retrieved[:k] ∩ Relevant| / |Relevant|

    Args:
        retrieved_ids: Sequence of retrieved chunk IDs ordered by rank.
        relevant_ids: Sequence or set of ground-truth relevant chunk IDs.
        k: Cutoff rank (must be a positive integer).

    Returns:
        Float score between 0.0 and 1.0.

    Raises:
        ValueError: If k <= 0 or if relevant_ids is empty.
    """
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    rel_set = set(relevant_ids)
    if not rel_set:
        raise ValueError("relevant_ids cannot be empty for Recall@k calculation.")

    if not retrieved_ids:
        return 0.0

    retrieved_k = set(retrieved_ids[:k])
    hits = len(retrieved_k & rel_set)
    return float(hits) / float(len(rel_set))


def compute_reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: Union[Sequence[str], Set[str]],
    max_k: Optional[int] = None,
) -> float:
    """Compute Reciprocal Rank (RR) for a single question.

    RR = 1 / rank of first relevant item in retrieved_ids, or 0.0 if not found.

    Args:
        retrieved_ids: Sequence of retrieved chunk IDs ordered by rank.
        relevant_ids: Sequence or set of ground-truth relevant chunk IDs.
        max_k: Optional rank cutoff after which items are ignored.

    Returns:
        Float reciprocal rank between 0.0 and 1.0.

    Raises:
        ValueError: If max_k <= 0 or if relevant_ids is empty.
    """
    if max_k is not None and (not isinstance(max_k, int) or max_k <= 0):
        raise ValueError(f"max_k must be a positive integer, got {max_k}")

    rel_set = set(relevant_ids)
    if not rel_set:
        raise ValueError("relevant_ids cannot be empty for RR calculation.")

    candidates = retrieved_ids[:max_k] if max_k is not None else retrieved_ids

    for rank, item_id in enumerate(candidates, start=1):
        if item_id in rel_set:
            return 1.0 / float(rank)

    return 0.0


def compute_hit_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Union[Sequence[str], Set[str]],
    k: int = 5,
) -> int:
    """Compute Hit@k (1 if at least one relevant item in top-k, else 0).

    Args:
        retrieved_ids: Sequence of retrieved chunk IDs ordered by rank.
        relevant_ids: Sequence or set of ground-truth relevant chunk IDs.
        k: Cutoff rank (must be a positive integer).

    Returns:
        Integer indicator: 1 for hit, 0 for miss.

    Raises:
        ValueError: If k <= 0 or if relevant_ids is empty.
    """
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    rel_set = set(relevant_ids)
    if not rel_set:
        raise ValueError("relevant_ids cannot be empty for Hit@k calculation.")

    if not retrieved_ids:
        return 0

    retrieved_k = set(retrieved_ids[:k])
    return 1 if len(retrieved_k & rel_set) > 0 else 0


def compute_precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Union[Sequence[str], Set[str]],
    k: int = 5,
) -> float:
    """Compute Precision@k for a single question.

    Precision@k = |Retrieved[:k] ∩ Relevant| / k

    Args:
        retrieved_ids: Sequence of retrieved chunk IDs ordered by rank.
        relevant_ids: Sequence or set of ground-truth relevant chunk IDs.
        k: Cutoff rank (must be a positive integer).

    Returns:
        Float score between 0.0 and 1.0.

    Raises:
        ValueError: If k <= 0 or if relevant_ids is empty.
    """
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    rel_set = set(relevant_ids)
    if not rel_set:
        raise ValueError("relevant_ids cannot be empty for Precision@k calculation.")

    if not retrieved_ids:
        return 0.0

    retrieved_k = set(retrieved_ids[:k])
    hits = len(retrieved_k & rel_set)
    return float(hits) / float(k)


def evaluate_question(
    retrieved_ids: Sequence[str],
    relevant_ids: Union[Sequence[str], Set[str]],
    k: int = 5,
) -> Dict[str, Any]:
    """Compute all evaluation metrics for a single question.

    Args:
        retrieved_ids: Sequence of retrieved chunk IDs ordered by rank.
        relevant_ids: Sequence or set of ground-truth relevant chunk IDs.
        k: Cutoff rank (default 5).

    Returns:
        Dictionary with per-question metric values:
            - 'recall_at_k': float
            - 'reciprocal_rank': float
            - 'hit_at_k': int
            - 'precision_at_k': float
            - 'is_unanswerable': bool
    """
    rel_set = set(relevant_ids)
    if not rel_set:
        return {
            "recall_at_k": 0.0,
            "reciprocal_rank": 0.0,
            "hit_at_k": 0,
            "precision_at_k": 0.0,
            "is_unanswerable": True,
        }

    return {
        "recall_at_k": round(compute_recall_at_k(retrieved_ids, rel_set, k=k), 4),
        "reciprocal_rank": round(compute_reciprocal_rank(retrieved_ids, rel_set, max_k=None), 4),
        "hit_at_k": compute_hit_at_k(retrieved_ids, rel_set, k=k),
        "precision_at_k": round(compute_precision_at_k(retrieved_ids, rel_set, k=k), 4),
        "is_unanswerable": False,
    }


def evaluate_dataset(
    eval_items: Sequence[Dict[str, Any]],
    k: int = 5,
) -> Dict[str, Any]:
    """Evaluate retrieval results across a benchmark dataset.

    Args:
        eval_items: Sequence of evaluation dictionaries, each containing:
            - 'qid': Question identifier string
            - 'retrieved_ids': Sequence of retrieved chunk IDs
            - 'relevant_ids': Sequence of ground-truth relevant chunk IDs
        k: Cutoff rank (default 5).

    Returns:
        Dictionary containing:
            - 'aggregate': {
                  'mean_recall_at_k': float,
                  'mrr': float,
                  'mean_hit_at_k': float,
                  'mean_precision_at_k': float,
                  'total_questions': int,
                  'answerable_questions': int,
                  'unanswerable_questions': int,
                  'k': int,
              }
            - 'per_question': List of dicts with question IDs and their metrics.

    Raises:
        ValueError: If k <= 0 or eval_items is not a sequence.
    """
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    if not isinstance(eval_items, (list, tuple)):
        raise ValueError(f"eval_items must be a list or tuple of dicts, got {type(eval_items)}")

    per_question: List[Dict[str, Any]] = []
    answerable_recalls: List[float] = []
    answerable_rrs: List[float] = []
    answerable_hits: List[int] = []
    answerable_precisions: List[float] = []

    unanswerable_count = 0

    for i, item in enumerate(eval_items):
        if not isinstance(item, dict):
            raise ValueError(f"Evaluation item at index {i} is not a dictionary.")

        qid = str(item.get("qid", f"q_{i}"))
        retrieved = item.get("retrieved_ids", [])
        relevant = item.get("relevant_ids", [])

        q_metrics = evaluate_question(retrieved, relevant, k=k)
        q_record = {
            "qid": qid,
            "k": k,
            **q_metrics,
        }
        per_question.append(q_record)

        if q_metrics["is_unanswerable"]:
            unanswerable_count += 1
        else:
            answerable_recalls.append(q_metrics["recall_at_k"])
            answerable_rrs.append(q_metrics["reciprocal_rank"])
            answerable_hits.append(q_metrics["hit_at_k"])
            answerable_precisions.append(q_metrics["precision_at_k"])

    n_ans = len(answerable_recalls)
    aggregate = {
        "mean_recall_at_k": round(sum(answerable_recalls) / n_ans, 4) if n_ans > 0 else 0.0,
        "mrr": round(sum(answerable_rrs) / n_ans, 4) if n_ans > 0 else 0.0,
        "mean_hit_at_k": round(sum(answerable_hits) / n_ans, 4) if n_ans > 0 else 0.0,
        "mean_precision_at_k": round(sum(answerable_precisions) / n_ans, 4) if n_ans > 0 else 0.0,
        "total_questions": len(eval_items),
        "answerable_questions": n_ans,
        "unanswerable_questions": unanswerable_count,
        "k": k,
    }

    return {
        "aggregate": aggregate,
        "per_question": per_question,
    }
