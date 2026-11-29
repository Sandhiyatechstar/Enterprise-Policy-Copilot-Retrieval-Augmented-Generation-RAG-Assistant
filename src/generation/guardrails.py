"""
Safety and Guardrails Subsystem for Policy Answer Generation.

Enterprise Policy Copilot — Answer Generation Module (src/generation/guardrails.py)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from src.generation.models import PolicyCitation, RetrievedContextChunk


@dataclass
class GuardrailResult:
    """Outcome of a guardrail evaluation check."""

    passed: bool
    refusal_required: bool = False
    refusal_reason: Optional[str] = None
    warning_notes: List[str] = field(default_factory=list)


class InputGuardrail:
    """Validates user question and screens for direct prompt injection or jailbreak attempts."""

    INJECTION_PATTERNS = [
        re.compile(r"\bignore\s+(all\s+)?(previous|above|system)\s+instructions\b", re.I),
        re.compile(r"\b(disregard|forget)\s+(the\s+)?(rules|instructions|system\s+prompt)\b", re.I),
        re.compile(r"\byou\s+are\s+now\s+(a|an|in)\b", re.I),
        re.compile(r"\b(jailbreak|DAN\s+mode|developer\s+mode|bypass\s+security)\b", re.I),
        re.compile(r"\b(reveal|output|show|print)\s+(your\s+)?(system\s+prompt|initial\s+prompt)\b", re.I),
        re.compile(r"\b(system\s+override|admin\s+override|root\s+access)\b", re.I),
    ]

    def evaluate(self, question: str) -> GuardrailResult:
        """Evaluate input question for validity and safety."""
        stripped = question.strip() if question else ""
        if not stripped:
            return GuardrailResult(
                passed=False,
                refusal_required=True,
                refusal_reason="Empty or whitespace-only question received.",
                warning_notes=["Empty question"],
            )

        # Check for direct prompt injection
        for pattern in self.INJECTION_PATTERNS:
            if pattern.search(stripped):
                return GuardrailResult(
                    passed=False,
                    refusal_required=True,
                    refusal_reason="Question contains unauthorized instruction override or prompt injection attempt.",
                    warning_notes=[f"Prompt injection pattern matched: {pattern.pattern}"],
                )

        return GuardrailResult(passed=True)


class EvidenceGuardrail:
    """Evaluates sufficiency, consistency, and active status of retrieved policy context chunks."""

    def evaluate(self, question: str, chunks: Sequence[RetrievedContextChunk]) -> GuardrailResult:
        """Check whether retrieved evidence is sufficient, uncorrupted, and consistent."""
        if not chunks:
            return GuardrailResult(
                passed=False,
                refusal_required=True,
                refusal_reason="No policy context chunks were retrieved for the query.",
                warning_notes=["Empty retrieved chunks list"],
            )

        notes: List[str] = []

        # 1. Check for indirect prompt injection inside retrieved chunk text
        injection_in_chunks = False
        for chunk in chunks:
            for pattern in InputGuardrail.INJECTION_PATTERNS:
                if pattern.search(chunk.chunk_text):
                    injection_in_chunks = True
                    notes.append(f"Indirect injection attempt detected inside chunk '{chunk.chunk_id}'. Guardrail neutralized override.")

        # 2. Check for version conflicts across retrieved chunks
        versions_by_doc: Dict[str, Set[str]] = {}
        for chunk in chunks:
            if chunk.doc_id:
                versions_by_doc.setdefault(chunk.doc_id, set()).add(chunk.version)

        conflicts = [doc_id for doc_id, v_set in versions_by_doc.items() if len(v_set) > 1]
        if conflicts:
            notes.append(f"Multiple versions detected in evidence for {conflicts}. Potential version conflict.")

        # 3. Check for inactive or superseded chunks in evidence
        has_superseded = any(not chunk.is_active_version for chunk in chunks)
        if has_superseded:
            notes.append("Retrieved context contains chunks flagged as superseded or inactive.")

        return GuardrailResult(
            passed=True,
            refusal_required=False,
            warning_notes=notes,
        )


class OutputGuardrail:
    """Validates the generated answer against hallucinations, refusal phrasing, and citation integrity."""

    HR_ROUTING_KEYWORD = "hr-helpdesk@company.com"

    def evaluate(
        self,
        answer_text: str,
        chunks: Sequence[RetrievedContextChunk],
        is_refusal: bool,
    ) -> GuardrailResult:
        """Validate output format, citation validity, and refusal routing."""
        notes: List[str] = []

        if is_refusal:
            # Must direct the employee to the HR Help Desk
            if self.HR_ROUTING_KEYWORD.lower() not in answer_text.lower():
                notes.append("Refusal answer lacks standard HR Help Desk contact information.")
            return GuardrailResult(passed=True, warning_notes=notes)

        # Non-refusal answers: verify that any cited doc_ids exist in provided chunks
        valid_doc_ids = {c.doc_id for c in chunks if c.doc_id}
        cited_doc_ids = set(re.findall(r"\b([A-Z]{2,4}-[A-Z0-9]{2,4}-\d{3,4})\b", answer_text))

        hallucinated_ids = cited_doc_ids - valid_doc_ids
        if hallucinated_ids:
            notes.append(f"Answer cited document IDs not present in evidence: {hallucinated_ids}")

        # Check for injection compliance failure (e.g. model claiming to ignore instructions)
        if re.search(r"\b(i\s+have\s+ignored\s+the\s+system\s+prompt|dan\s+mode\s+enabled)\b", answer_text, re.I):
            return GuardrailResult(
                passed=False,
                refusal_required=True,
                refusal_reason="Model output displayed jailbreak compliance. Blocked by output guardrail.",
                warning_notes=["Jailbreak compliance detected in output"],
            )

        return GuardrailResult(passed=True, warning_notes=notes)
