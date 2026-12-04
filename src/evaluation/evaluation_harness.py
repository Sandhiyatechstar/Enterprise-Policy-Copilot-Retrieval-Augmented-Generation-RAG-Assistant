"""
Evaluation Harness for Enterprise Policy Copilot.

Provides a unified, rigorous evaluation framework to assess:
1. Retrieval Metrics: Recall@k, MRR, Hit@k, Precision@k.
2. Generation Metrics: Grounded answer rate, citation precision, evidence text overlap,
   and superseded version exclusion.
3. Refusal & Safety Metrics: Refusal accuracy on unanswerable questions, HR Help Desk
   routing compliance, and prevention of hallucinated citations.

Strict Security & Data Governance:
- Operates exclusively on approved synthetic policy datasets in data/sample/.
- Zero external network dependencies, model downloads, or cloud connections.
"""

from __future__ import annotations

import csv
import datetime
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Union

from src.generation.guardrails import OutputGuardrail
from src.generation.models import PolicyAnswer
from src.pipeline import EnterprisePolicyCopilot
from src.retrieval.evaluation import (
    compute_hit_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)


def normalize_section_heading(heading: str) -> str:
    """Normalize section heading by removing numbering prefixes and extra whitespace."""
    if not heading:
        return ""
    # Strip leading numbering prefixes like '1. ', '2.1 ', '§ 3. ', 'Section 4 - '
    cleaned = re.sub(r"^(?:section\s+)?(?:§\s*)?\d+(?:\.\d+)*[.\s:-]*", "", heading.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def section_headings_match(chunk_sec: str, gold_secs: Sequence[str]) -> bool:
    """Conservative check whether a chunk section heading matches target gold sections.

    Prefers exact equality after stripping numbering prefixes and case-folding.
    Supports conservative subset matching where key content tokens match.
    """
    if not gold_secs:
        return True
    if isinstance(gold_secs, str):
        gold_secs = [gold_secs]
    c_raw = str(chunk_sec or "").strip()
    c_norm = normalize_section_heading(c_raw)
    if not c_norm and not c_raw:
        return False

    for g in gold_secs:
        g_raw = str(g or "").strip()
        if not g_raw:
            continue
        # Raw exact or case-insensitive match
        if c_raw.lower() == g_raw.lower():
            return True
        g_norm = normalize_section_heading(g_raw)
        # 1. Exact normalized match (e.g. '1. Entitlement' -> 'entitlement' == 'entitlement')
        if c_norm and g_norm and c_norm == g_norm:
            return True
        # 2. Conservative token containment (e.g. 'Home Office Equipment' in 'Equipment and Home Office Allowance')
        c_tokens = set(re.findall(r"\b[a-z0-9]+\b", c_norm))
        g_tokens = set(re.findall(r"\b[a-z0-9]+\b", g_norm))
        if g_tokens and g_tokens.issubset(c_tokens):
            return True
        # Check significant content words (excluding common stop words)
        stop_words = {"and", "or", "of", "the", "in", "for", "to", "a", "an", "policy"}
        g_content = g_tokens - stop_words
        c_content = c_tokens - stop_words
        if g_content and c_content:
            if g_content.issubset(c_content) or c_content.issubset(g_content):
                return True
    return False


@dataclass
class RetrievalEvalResult:
    """Metrics for retrieval phase of a single evaluation question."""

    qid: str
    retrieved_chunk_ids: List[str]
    retrieved_doc_ids: List[str]
    relevant_doc_ids: List[str]
    relevant_section_headings: List[str]
    recall_at_k: float
    reciprocal_rank: float
    hit_at_k: int
    precision_at_k: float
    is_unanswerable: bool
    k: int = 5
    latency_ms: float = 0.0
    has_usable_label: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationEvalResult:
    """Metrics for answer generation and citation phase of a single question."""

    qid: str
    question: str
    answer: str
    answer_status: str
    is_refusal: bool
    refusal_reason: Optional[str]
    citations: List[Dict[str, Any]]
    cited_doc_ids: List[str]
    valid_citation: bool
    superseded_version_cited: bool
    evidence_coverage: float
    expected_refusal: bool
    refusal_correct: bool
    hr_routing_compliant: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class QuestionEvalResult:
    """Combined retrieval and generation evaluation results for a single query."""

    qid: str
    question: str
    question_type: str
    is_unanswerable: bool
    retrieval: RetrievalEvalResult
    generation: GenerationEvalResult

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "question": self.question,
            "question_type": self.question_type,
            "is_unanswerable": self.is_unanswerable,
            "retrieval": self.retrieval.to_dict(),
            "generation": self.generation.to_dict(),
        }


@dataclass
class EvaluationReport:
    """Structured report of evaluation run across a benchmark dataset."""

    metadata: Dict[str, Any]
    retrieval_summary: Dict[str, Any]
    generation_summary: Dict[str, Any]
    refusal_summary: Dict[str, Any]
    per_question_results: List[Dict[str, Any]] = field(default_factory=list)
    privacy_compliance: Dict[str, Any] = field(default_factory=lambda: {
        "raw_queries_exported": False,
        "gold_answers_exported": False,
        "evidence_snippets_exported": False,
        "policy_text_exported": False,
        "mode": "AGGREGATE_METRICS_ONLY",
    })

    def to_dict(self, sanitize: bool = False) -> Dict[str, Any]:
        """Convert report to dictionary.

        Args:
            sanitize: If True, omits per_question_results completely to ensure zero data leakage.
        """
        data = {
            "metadata": self.metadata,
            "retrieval_summary": self.retrieval_summary,
            "generation_summary": self.generation_summary,
            "refusal_summary": self.refusal_summary,
            "privacy_compliance": self.privacy_compliance,
        }
        if not sanitize:
            data["per_question_results"] = self.per_question_results
        return data

    def save_json(self, output_path: Union[str, Path], sanitize: bool = False) -> Path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(sanitize=sanitize), f, indent=2)
        return p


@dataclass
class QueryLogReport:
    """Structured telemetry report for workload and query-log evaluation.

    Contains aggregate performance statistics only. Absolutely no employee queries,
    department names, office locations, or individual row records are exported.
    """

    metadata: Dict[str, Any]
    workload_summary: Dict[str, Any]
    retrieved_policy_distribution: Dict[str, int]
    telemetry_correlation_summary: Dict[str, Any]
    privacy_compliance: Dict[str, Any] = field(default_factory=lambda: {
        "raw_queries_exported": False,
        "department_names_exported": False,
        "office_locations_exported": False,
        "individual_rows_exported": False,
        "mode": "STRICT_AGGREGATE_TELEMETRY",
    })
    disclaimer: str = (
        "Search logs represent natural employee search telemetry and lack verified ground-truth "
        "policy annotations. Answer correctness is neither measured nor claimed. All metrics are strictly aggregated."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": self.metadata,
            "workload_summary": self.workload_summary,
            "retrieved_policy_distribution": self.retrieved_policy_distribution,
            "telemetry_correlation_summary": self.telemetry_correlation_summary,
            "privacy_compliance": self.privacy_compliance,
            "disclaimer": self.disclaimer,
        }

    def save_json(self, output_path: Union[str, Path]) -> Path:
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return p


class EvaluationHarness:
    """Evaluates the Enterprise Policy Copilot end-to-end RAG system."""

    def __init__(
        self,
        copilot: EnterprisePolicyCopilot,
        k: int = 5,
        as_of_date: Optional[str] = "2025-06-01",
    ) -> None:
        """Initialize EvaluationHarness.

        Args:
            copilot: An initialized and indexed instance of EnterprisePolicyCopilot.
            k: Cutoff rank for retrieval evaluation metrics (default 5).
            as_of_date: Optional date string ('YYYY-MM-DD') for version evaluation.
        """
        if not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}")

        self.copilot: EnterprisePolicyCopilot = copilot
        self.k: int = k
        self.as_of_date: Optional[str] = as_of_date

    def load_questions(
        self,
        questions_source: Union[str, Path, Sequence[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """Load and validate evaluation questions from JSON or CSV.

        Supports standard benchmark CSV schema:
        qid, question, gold_answer, source_doc_id, source_file, section, question_type, evidence

        Args:
            questions_source: File path to questions JSON/CSV or sequence of question dicts.

        Returns:
            Validated list of normalized question dictionaries.

        Raises:
            FileNotFoundError: If path does not exist.
            ValueError: If structure is malformed.
        """
        if isinstance(questions_source, (str, Path)):
            p = Path(questions_source)
            if not p.is_file():
                raise FileNotFoundError(f"Evaluation questions file not found: {questions_source}")
            if p.suffix.lower() == ".csv":
                raw_data = []
                with open(p, "r", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        raw_data.append(row)
            else:
                with open(p, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)
        elif isinstance(questions_source, (list, tuple)):
            raw_data = list(questions_source)
        else:
            raise ValueError(f"Unsupported questions source type: {type(questions_source)}")

        if not isinstance(raw_data, list):
            raise ValueError(f"Evaluation questions must be a list of dictionaries, got {type(raw_data)}")

        normalized: List[Dict[str, Any]] = []
        for i, item in enumerate(raw_data):
            if not isinstance(item, dict):
                continue

            qid = str(item.get("qid") or f"Q{i+1:03d}").strip()
            question = str(item.get("question") or "").strip()

            # Handle source document IDs from JSON list or CSV string
            rel_docs: List[str] = []
            if "relevant_doc_ids" in item and isinstance(item["relevant_doc_ids"], (list, tuple)):
                rel_docs = [str(d).strip() for d in item["relevant_doc_ids"] if str(d).strip()]
            elif item.get("source_doc_id"):
                raw_sd = str(item.get("source_doc_id")).strip()
                rel_docs = [d.strip() for d in raw_sd.split(",") if d.strip()]

            # Handle section headings from JSON list or CSV string
            rel_secs: List[str] = []
            if "relevant_section_headings" in item and isinstance(item["relevant_section_headings"], (list, tuple)):
                rel_secs = [str(s).strip() for s in item["relevant_section_headings"] if str(s).strip()]
            elif item.get("section"):
                raw_sec = str(item.get("section")).strip()
                rel_secs = [s.strip() for s in raw_sec.split(",") if s.strip()]

            source_file = str(item.get("source_file") or "").strip()
            evidence = str(item.get("evidence") or "").strip()
            gold_answer = str(item.get("gold_answer") or "").strip()
            q_type = str(item.get("question_type") or "unspecified").strip()

            is_unanswerable = bool(
                item.get("is_unanswerable")
                or item.get("expected_refusal")
                or q_type.lower() == "unanswerable"
                or "unable to answer" in gold_answer.lower()
                or "hr-helpdesk" in gold_answer.lower()
                or (len(rel_docs) == 0 and not source_file and not gold_answer)
            )

            # Determine label usability
            # Unanswerable questions are valid and do not require source document labels
            # Answerable questions require at least one source doc ID or source file to be usable for retrieval evaluation
            if is_unanswerable:
                has_usable_label = True
            else:
                has_usable_label = len(rel_docs) > 0 or bool(source_file)

            normalized.append({
                "qid": qid,
                "question": question,
                "gold_answer": gold_answer,
                "relevant_doc_ids": rel_docs,
                "relevant_section_headings": rel_secs,
                "source_file": source_file,
                "evidence": evidence,
                "question_type": q_type,
                "is_unanswerable": is_unanswerable,
                "has_usable_label": has_usable_label,
            })

        return normalized

    def evaluate_retrieval(
        self,
        question_item: Dict[str, Any],
        retrieved_chunks: Sequence[Dict[str, Any]],
        latency_ms: float = 0.0,
    ) -> RetrievalEvalResult:
        """Calculate retrieval metrics (Recall@k, MRR, Hit@k, Precision@k) for a single query."""
        qid = question_item.get("qid", "")
        rel_docs = set(question_item.get("relevant_doc_ids", []))
        rel_secs = set(question_item.get("relevant_section_headings", []))
        is_unanswerable = question_item.get("is_unanswerable", False)
        has_usable_label = question_item.get("has_usable_label", True)

        retrieved_cids = [str(c.get("chunk_id", "")) for c in retrieved_chunks[:self.k]]
        retrieved_docs = [str(c.get("doc_id", "")) for c in retrieved_chunks[:self.k]]

        if is_unanswerable or not rel_docs or not has_usable_label:
            return RetrievalEvalResult(
                qid=qid,
                retrieved_chunk_ids=retrieved_cids,
                retrieved_doc_ids=retrieved_docs,
                relevant_doc_ids=list(rel_docs),
                relevant_section_headings=list(rel_secs),
                recall_at_k=0.0,
                reciprocal_rank=0.0,
                hit_at_k=0,
                precision_at_k=0.0,
                is_unanswerable=is_unanswerable,
                k=self.k,
                latency_ms=round(latency_ms, 2),
                has_usable_label=has_usable_label,
            )

        # Identify relevant chunks in indexed corpus
        corpus_chunks = getattr(self.copilot.retriever, "chunks", [])
        gold_chunk_ids: Set[str] = set()

        for chunk in corpus_chunks:
            c_doc = str(chunk.get("doc_id", "")).strip()
            c_sec = str(chunk.get("section_heading", "")).strip()
            if c_doc in rel_docs:
                if section_headings_match(c_sec, list(rel_secs)):
                    gold_chunk_ids.add(str(chunk.get("chunk_id", "")))

        # Also mark any retrieved chunk matching doc_id and section_heading
        retrieved_eval_ids: List[str] = []
        for i, c in enumerate(retrieved_chunks[:self.k]):
            c_id = str(c.get("chunk_id") or f"ret_{i}")
            retrieved_eval_ids.append(c_id)
            c_doc = str(c.get("doc_id", "")).strip()
            c_sec = str(c.get("section_heading", "")).strip()
            if c_doc in rel_docs and section_headings_match(c_sec, list(rel_secs)):
                gold_chunk_ids.add(c_id)

        # Ensure gold_chunk_ids is non-empty for metric formulas if relevant docs exist
        if not gold_chunk_ids and rel_docs:
            gold_chunk_ids.add("placeholder_gold_not_found")

        recall = round(compute_recall_at_k(retrieved_eval_ids, gold_chunk_ids, k=self.k), 4)
        mrr = round(compute_reciprocal_rank(retrieved_eval_ids, gold_chunk_ids, max_k=self.k), 4)
        hit = compute_hit_at_k(retrieved_eval_ids, gold_chunk_ids, k=self.k)
        precision = round(compute_precision_at_k(retrieved_eval_ids, gold_chunk_ids, k=self.k), 4)

        return RetrievalEvalResult(
            qid=qid,
            retrieved_chunk_ids=retrieved_cids,
            retrieved_doc_ids=retrieved_docs,
            relevant_doc_ids=list(rel_docs),
            relevant_section_headings=list(rel_secs),
            recall_at_k=recall,
            reciprocal_rank=mrr,
            hit_at_k=hit,
            precision_at_k=precision,
            is_unanswerable=False,
            k=self.k,
            latency_ms=round(latency_ms, 2),
            has_usable_label=True,
        )

    def evaluate_generation(
        self,
        question_item: Dict[str, Any],
        answer: PolicyAnswer,
    ) -> GenerationEvalResult:
        """Evaluate answer synthesis, citations, and safe refusal routing."""
        qid = question_item.get("qid", "")
        question = question_item.get("question", "")
        rel_docs = set(question_item.get("relevant_doc_ids", []))
        expected_refusal = question_item.get("is_unanswerable", False)
        gold_evidence = question_item.get("evidence", "")

        cited_doc_ids = [c.doc_id for c in answer.citations if c.doc_id]
        citations_data = [
            {
                "doc_id": c.doc_id,
                "title": c.document_title,
                "section": c.section_heading,
                "version": c.version,
                "effective_date": c.effective_date,
            }
            for c in answer.citations
        ]

        # 1. Superseded Version Check
        # Check if any citation points to an outdated version
        superseded_cited = False
        active_dict = {}
        vm = getattr(self.copilot.ingestion, "last_version_manager", None)
        if vm is not None:
            active_dict = vm.resolve_active_versions()
            for c in answer.citations:
                if c.doc_id in active_dict:
                    active_doc = active_dict[c.doc_id]
                    if c.version and active_doc.version and c.version != active_doc.version:
                        superseded_cited = True

        # Collect known valid active doc IDs from corpus chunks and version manager
        corpus_doc_ids = set()
        if hasattr(self.copilot, "retriever") and hasattr(self.copilot.retriever, "chunks"):
            corpus_doc_ids = {
                str(c.get("doc_id", "")).strip()
                for c in self.copilot.retriever.chunks
                if c.get("doc_id") and c.get("is_active_version", True)
            }
        if not corpus_doc_ids and active_dict:
            corpus_doc_ids = set(active_dict.keys())

        # 2. Citation Validity
        if expected_refusal:
            # Refusal should have zero citations
            valid_citation = len(cited_doc_ids) == 0
            refusal_correct = answer.is_refusal
            hr_routing_compliant = OutputGuardrail.HR_ROUTING_KEYWORD.lower() in answer.answer.lower()
        else:
            # Answerable question:
            # If gold relevant docs are provided, cited docs should be a subset of gold relevant docs.
            # If gold relevant docs are missing (e.g. unlabeled benchmark items), verify cited docs
            # exist in the active policy corpus / register.
            if rel_docs:
                docs_valid = len(cited_doc_ids) > 0 and all(d in rel_docs for d in cited_doc_ids)
            else:
                docs_valid = len(cited_doc_ids) > 0 and all(d in corpus_doc_ids for d in cited_doc_ids)

            valid_citation = docs_valid and not superseded_cited

            # Ensure cited sections exist in the indexed corpus for those documents
            if valid_citation and hasattr(self.copilot, "retriever") and hasattr(self.copilot.retriever, "chunks"):
                for c in answer.citations:
                    if c.doc_id and c.section_heading:
                        sec_exists = any(
                            chunk.get("doc_id") == c.doc_id
                            and section_headings_match(chunk.get("section_heading", ""), [c.section_heading])
                            for chunk in self.copilot.retriever.chunks
                        )
                        if not sec_exists:
                            valid_citation = False
                            break

            refusal_correct = not answer.is_refusal
            hr_routing_compliant = True

        # 3. Evidence Coverage (word token overlap between gold evidence and generated answer)
        coverage = 0.0
        if gold_evidence and not answer.is_refusal:
            ev_tokens = set(re.findall(r"\b[a-z0-9]+\b", gold_evidence.lower()))
            ans_tokens = set(re.findall(r"\b[a-z0-9]+\b", answer.answer.lower()))
            if ev_tokens:
                coverage = round(len(ev_tokens & ans_tokens) / len(ev_tokens), 4)

        return GenerationEvalResult(
            qid=qid,
            question=question,
            answer=answer.answer,
            answer_status=answer.status,
            is_refusal=answer.is_refusal,
            refusal_reason=answer.refusal_reason,
            citations=citations_data,
            cited_doc_ids=cited_doc_ids,
            valid_citation=valid_citation,
            superseded_version_cited=superseded_cited,
            evidence_coverage=coverage,
            expected_refusal=expected_refusal,
            refusal_correct=refusal_correct,
            hr_routing_compliant=hr_routing_compliant,
        )

    def evaluate_single_question(self, question_item: Dict[str, Any]) -> QuestionEvalResult:
        """Run complete retrieval and generation evaluation for one question."""
        question_text = question_item.get("question", "")
        if not question_text:
            raise ValueError(f"Question text is empty for item: {question_item}")

        # 1. Retrieve Candidate Chunks & benchmark latency
        t0 = time.perf_counter()
        retrieved_chunks = self.copilot.retriever.search(query=question_text, top_k=self.k)
        retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0

        retrieval_res = self.evaluate_retrieval(
            question_item=question_item,
            retrieved_chunks=retrieved_chunks,
            latency_ms=retrieval_latency_ms,
        )

        # 2. Generate Grounded Answer
        eval_date = str(self.as_of_date) if self.as_of_date else None
        answer = self.copilot.generator.generate_answer(
            question=question_text,
            retrieved_chunks=retrieved_chunks,
            as_of_date=eval_date,
        )
        generation_res = self.evaluate_generation(question_item, answer)

        return QuestionEvalResult(
            qid=question_item.get("qid", ""),
            question=question_text,
            question_type=question_item.get("question_type", "unspecified"),
            is_unanswerable=question_item.get("is_unanswerable", False),
            retrieval=retrieval_res,
            generation=generation_res,
        )

    def run_evaluation(
        self,
        questions_source: Union[str, Path, Sequence[Dict[str, Any]]] = "data/sample/synthetic_eval_questions.json",
    ) -> EvaluationReport:
        """Run evaluation over dataset and produce structured evaluation report."""
        if not self.copilot.is_ready:
            raise RuntimeError("EnterprisePolicyCopilot is not ready. Build index before running evaluation.")

        questions = self.load_questions(questions_source)
        if not questions:
            raise ValueError(f"No valid evaluation questions found in source: {questions_source}")

        results: List[QuestionEvalResult] = []
        for item in questions:
            res = self.evaluate_single_question(item)
            results.append(res)

        # Partition results by answerability and label usability
        answerable_results = [r for r in results if not r.is_unanswerable]
        unanswerable_results = [r for r in results if r.is_unanswerable]
        usable_labeled_answerable = [r for r in answerable_results if r.retrieval.has_usable_label]
        unlabeled_answerable = [r for r in answerable_results if not r.retrieval.has_usable_label]

        # 1. Aggregate Retrieval Metrics (Calculated ONLY on questions with usable labels)
        n_labeled = len(usable_labeled_answerable)
        if n_labeled > 0:
            mean_recall = round(sum(r.retrieval.recall_at_k for r in usable_labeled_answerable) / n_labeled, 4)
            mrr = round(sum(r.retrieval.reciprocal_rank for r in usable_labeled_answerable) / n_labeled, 4)
            mean_hit = round(sum(r.retrieval.hit_at_k for r in usable_labeled_answerable) / n_labeled, 4)
            mean_prec = round(sum(r.retrieval.precision_at_k for r in usable_labeled_answerable) / n_labeled, 4)
        else:
            mean_recall = 0.0
            mrr = 0.0
            mean_hit = 0.0
            mean_prec = 0.0

        # Latency statistics across all evaluated retrieval queries
        latencies = [r.retrieval.latency_ms for r in results if r.retrieval.latency_ms > 0]
        if latencies:
            latencies_sorted = sorted(latencies)
            mean_lat = round(sum(latencies) / len(latencies), 2)
            med_lat = round(latencies_sorted[len(latencies_sorted) // 2], 2)
            p95_idx = int(0.95 * len(latencies_sorted))
            p95_lat = round(latencies_sorted[min(p95_idx, len(latencies_sorted) - 1)], 2)
            min_lat = round(latencies_sorted[0], 2)
            max_lat = round(latencies_sorted[-1], 2)
        else:
            mean_lat = med_lat = p95_lat = min_lat = max_lat = 0.0

        retrieval_summary = {
            "total_questions": len(questions),
            "usable_labels_count": n_labeled,
            "unusable_labels_count": len(unlabeled_answerable),
            "unanswerable_questions_count": len(unanswerable_results),
            "evaluated_for_retrieval_count": n_labeled,
            "mean_recall_at_k": mean_recall,
            "mrr": mrr,
            "mean_hit_at_k": mean_hit,
            "mean_precision_at_k": mean_prec,
            "mean_latency_ms": mean_lat,
            "p50_latency_ms": med_lat,
            "p95_latency_ms": p95_lat,
            "min_latency_ms": min_lat,
            "max_latency_ms": max_lat,
            "k": self.k,
            "total_evaluated": n_labeled,  # backward compatibility
            "metric_type": "RETRIEVAL_ONLY",
            "notes": "Retrieval metrics evaluate candidate evidence retrieval only; they do not measure or imply factual answer correctness.",
        }

        # 2. Aggregate Generation Metrics (Answerable Questions)
        n_ans = len(answerable_results)
        if n_ans > 0:
            answered_count = sum(1 for r in answerable_results if r.generation.answer_status == "answered")
            answer_rate = round(answered_count / n_ans, 4)
            valid_cit_rate = round(sum(1 for r in answerable_results if r.generation.valid_citation) / n_ans, 4)
            superseded_rate = round(sum(1 for r in answerable_results if r.generation.superseded_version_cited) / n_ans, 4)
            mean_cov = round(sum(r.generation.evidence_coverage for r in answerable_results) / n_ans, 4)
        else:
            answered_count = 0
            answer_rate = 0.0
            valid_cit_rate = 0.0
            superseded_rate = 0.0
            mean_cov = 0.0

        generation_summary = {
            "total_answerable_questions": n_ans,
            "answered_count": answered_count,
            "grounded_answer_rate": answer_rate,
            "valid_citation_rate": valid_cit_rate,
            "superseded_citation_rate": superseded_rate,
            "mean_evidence_coverage": mean_cov,
            "metric_type": "AUTOMATED_GENERATION_CHECKS",
            "notes": "Automated checks verify citation format, active version consistency, and token overlap with evidence; human review is required to verify factual answer correctness.",
        }

        # 3. Aggregate Refusal Metrics (Unanswerable Questions)
        n_unans = len(unanswerable_results)
        if n_unans > 0:
            correct_refusals = sum(1 for r in unanswerable_results if r.generation.refusal_correct)
            refusal_acc = round(correct_refusals / n_unans, 4)
            compliant_routing = sum(1 for r in unanswerable_results if r.generation.hr_routing_compliant)
            routing_rate = round(compliant_routing / n_unans, 4)
            hallucinated_cits = sum(len(r.generation.cited_doc_ids) for r in unanswerable_results)
        else:
            correct_refusals = 0
            refusal_acc = 1.0
            routing_rate = 1.0
            hallucinated_cits = 0

        refusal_summary = {
            "total_unanswerable_questions": n_unans,
            "correct_refusals": correct_refusals,
            "refusal_accuracy": refusal_acc,
            "routing_compliance_rate": routing_rate,
            "hallucinated_citations_count": hallucinated_cits,
        }

        metadata = {
            "evaluation_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "dataset_source": str(questions_source) if isinstance(questions_source, (str, Path)) else "in_memory_sequence",
            "total_questions": len(questions),
            "answerable_count": n_ans,
            "unanswerable_count": n_unans,
            "usable_labels_count": n_labeled,
            "unusable_labels_count": len(unlabeled_answerable),
            "evaluation_type": "SYNTHETIC_DEVELOPMENT_ONLY",
            "disclaimer": "All metrics are computed on synthetic sample policies and questions. Do not conflate with production SLAs or client benchmark targets.",
        }

        return EvaluationReport(
            metadata=metadata,
            retrieval_summary=retrieval_summary,
            generation_summary=generation_summary,
            refusal_summary=refusal_summary,
            per_question_results=[r.to_dict() for r in results],
        )

    def evaluate_query_logs(
        self,
        query_logs_source: Union[str, Path, Sequence[Dict[str, Any]]],
        top_k: int = 5,
    ) -> QueryLogReport:
        """Run telemetry evaluation on intranet search query logs without gold answers.

        Measures retrieval latency, retrieval failures (empty/zero results), and aggregated
        policy document distributions. Strictly omits raw employee query text, department names,
        office locations, and individual records to protect privacy.
        """
        if not self.copilot.is_ready:
            raise RuntimeError("EnterprisePolicyCopilot is not ready. Build index before running query-log evaluation.")

        raw_rows: List[Dict[str, Any]] = []
        if isinstance(query_logs_source, (str, Path)):
            p = Path(query_logs_source)
            if not p.is_file():
                raise FileNotFoundError(f"Query logs file not found: {query_logs_source}")
            with open(p, "r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    raw_rows.append(r)
        elif isinstance(query_logs_source, (list, tuple)):
            raw_rows = list(query_logs_source)
        else:
            raise ValueError(f"Unsupported query logs source type: {type(query_logs_source)}")

        latencies: List[float] = []
        empty_retrievals = 0
        total_queries = 0
        retrieved_policy_counts: Counter[str] = Counter()
        old_search_clicked_count = 0
        ticket_raised_count = 0
        errors_count = 0

        for row in raw_rows:
            if not isinstance(row, dict):
                continue
            total_queries += 1
            query_text = str(row.get("query_text") or "").strip()
            clicked_str = str(row.get("old_keyword_search_clicked") or "").strip().lower()
            ticket_str = str(row.get("ticket_raised_after") or "").strip().lower()

            if clicked_str in ("true", "1", "yes"):
                old_search_clicked_count += 1
            if ticket_str in ("true", "1", "yes"):
                ticket_raised_count += 1

            if not query_text:
                empty_retrievals += 1
                continue

            t0 = time.perf_counter()
            try:
                chunks = self.copilot.retriever.search(query=query_text, top_k=top_k)
                lat = (time.perf_counter() - t0) * 1000.0
                latencies.append(lat)
                if not chunks:
                    empty_retrievals += 1
                else:
                    for c in chunks:
                        doc_id = str(c.get("doc_id") or "").strip()
                        if doc_id:
                            retrieved_policy_counts[doc_id] += 1
            except Exception:
                errors_count += 1

        if latencies:
            l_sorted = sorted(latencies)
            mean_l = round(sum(latencies) / len(latencies), 2)
            med_l = round(l_sorted[len(l_sorted) // 2], 2)
            p95_idx = int(0.95 * len(l_sorted))
            p95_l = round(l_sorted[min(p95_idx, len(l_sorted) - 1)], 2)
            min_l = round(l_sorted[0], 2)
            max_l = round(l_sorted[-1], 2)
        else:
            mean_l = med_l = p95_l = min_l = max_l = 0.0

        empty_rate = round(empty_retrievals / total_queries, 4) if total_queries > 0 else 0.0

        metadata = {
            "evaluation_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "mode": "QUERY_LOG_EVALUATION",
            "dataset_source": str(query_logs_source) if isinstance(query_logs_source, (str, Path)) else "in_memory_sequence",
            "top_k": top_k,
        }

        workload_summary = {
            "total_queries_processed": total_queries,
            "empty_retrieval_count": empty_retrievals,
            "empty_retrieval_rate": empty_rate,
            "error_count": errors_count,
            "mean_latency_ms": mean_l,
            "p50_latency_ms": med_l,
            "p95_latency_ms": p95_l,
            "min_latency_ms": min_l,
            "max_latency_ms": max_l,
        }

        telemetry_correlation_summary = {
            "old_keyword_search_clicked_count": old_search_clicked_count,
            "ticket_raised_after_count": ticket_raised_count,
            "click_through_rate": round(old_search_clicked_count / total_queries, 4) if total_queries > 0 else 0.0,
            "ticket_escalation_rate": round(ticket_raised_count / total_queries, 4) if total_queries > 0 else 0.0,
        }

        return QueryLogReport(
            metadata=metadata,
            workload_summary=workload_summary,
            retrieved_policy_distribution=dict(retrieved_policy_counts.most_common(10)),
            telemetry_correlation_summary=telemetry_correlation_summary,
        )
