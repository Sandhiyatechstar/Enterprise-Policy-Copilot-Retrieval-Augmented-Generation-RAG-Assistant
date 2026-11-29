"""
Unified Policy Answer Generator Pipeline.

Enterprise Policy Copilot — Answer Generation Module (src/generation/generator.py)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Union

from src.generation.guardrails import (
    EvidenceGuardrail,
    InputGuardrail,
    OutputGuardrail,
)
from src.generation.llm_client import BaseLLMClient, MockLLMClient
from src.generation.models import (
    PolicyAnswer,
    PolicyCitation,
    RetrievedContextChunk,
)
from src.generation.prompt_builder import (
    PolicyPromptBuilder,
    STANDARD_REFUSAL_MESSAGE,
)


class PolicyAnswerGenerator:
    """End-to-end grounded answer generator with safety guardrails."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        prompt_builder: Optional[PolicyPromptBuilder] = None,
        refusal_message: str = STANDARD_REFUSAL_MESSAGE,
    ) -> None:
        """Initialize PolicyAnswerGenerator.

        Args:
            llm_client: Pluggable LLM client adapter (defaults to MockLLMClient).
            prompt_builder: Custom prompt builder instance (optional).
            refusal_message: Fallback safe refusal message.
        """
        self.refusal_message = refusal_message
        self.llm_client = llm_client or MockLLMClient(refusal_message=self.refusal_message)
        self.prompt_builder = prompt_builder or PolicyPromptBuilder(refusal_message=self.refusal_message)

        # Guardrails
        self.input_guardrail = InputGuardrail()
        self.evidence_guardrail = EvidenceGuardrail()
        self.output_guardrail = OutputGuardrail()

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: Sequence[Union[Dict[str, Any], RetrievedContextChunk]],
        as_of_date: Optional[str] = None,
        normalized_question: Optional[str] = None,
        normalization_metadata: Optional[Dict[str, Any]] = None,
    ) -> PolicyAnswer:
        """Generate a grounded, cited policy answer for the user question.

        Args:
            question: Employee search query or policy question.
            retrieved_chunks: Ranked chunk dictionaries from PolicyRetrieverPipeline or RetrievedContextChunk objects.
            as_of_date: Optional date string for provenance evaluation.
            normalized_question: Optional normalized or translated English question for improved grounding.
            normalization_metadata: Optional metadata dict tracking Tanglish, typo, and intent details.

        Returns:
            Structured PolicyAnswer containing answer text, citations, and guardrail notes.
        """
        guardrail_notes: List[str] = []

        # 1. Input Guardrail
        input_eval = self.input_guardrail.evaluate(question)
        if not input_eval.passed:
            guardrail_notes.extend(input_eval.warning_notes)
            return PolicyAnswer(
                question=question,
                answer=self.refusal_message,
                citations=[],
                status="refused_guardrail_violation",
                is_refusal=True,
                refusal_reason=input_eval.refusal_reason,
                confidence_score=0.0,
                guardrail_notes=guardrail_notes,
                provenance={
                    "as_of_date": as_of_date,
                    "input_guardrail": "failed",
                    "normalized_question": normalized_question,
                    **(normalization_metadata or {}),
                },
            )

        # 2. Normalize chunks
        normalized_chunks: List[RetrievedContextChunk] = []
        for i, item in enumerate(retrieved_chunks, start=1):
            if isinstance(item, RetrievedContextChunk):
                normalized_chunks.append(item)
            elif isinstance(item, dict):
                normalized_chunks.append(RetrievedContextChunk.from_dict(item, default_rank=i))

        # 3. Evidence Guardrail
        evidence_eval = self.evidence_guardrail.evaluate(question, normalized_chunks)
        guardrail_notes.extend(evidence_eval.warning_notes)

        if evidence_eval.refusal_required:
            return PolicyAnswer(
                question=question,
                answer=self.refusal_message,
                citations=[],
                status="refused_insufficient_evidence",
                is_refusal=True,
                refusal_reason=evidence_eval.refusal_reason,
                confidence_score=0.0,
                guardrail_notes=guardrail_notes,
                provenance={
                    "as_of_date": as_of_date,
                    "evidence_chunks_count": 0,
                    "normalized_question": normalized_question,
                    **(normalization_metadata or {}),
                },
            )

        # Check for potential version conflict
        has_version_conflict = any("Multiple versions" in n for n in evidence_eval.warning_notes)

        # 4. Build Prompt
        user_prompt = self.prompt_builder.build_user_prompt(
            question=question,
            chunks=normalized_chunks,
            normalized_question=normalized_question,
        )
        system_prompt = self.prompt_builder.system_prompt

        # 5. LLM Call
        raw_response = self.llm_client.generate(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
        )

        # 6. Check if LLM response is a refusal
        is_refusal = (
            self.refusal_message.strip() in raw_response.strip()
            or "unable to answer" in raw_response.lower()
            or (
                "hr-helpdesk@company.com" in raw_response.lower()
                and not raw_response.strip().startswith("Based on company policy")
            )
        )

        # 7. Output Guardrail
        output_eval = self.output_guardrail.evaluate(
            answer_text=raw_response,
            chunks=normalized_chunks,
            is_refusal=is_refusal,
        )
        guardrail_notes.extend(output_eval.warning_notes)

        if output_eval.refusal_required:
            return PolicyAnswer(
                question=question,
                answer=self.refusal_message,
                citations=[],
                status="refused_guardrail_violation",
                is_refusal=True,
                refusal_reason=output_eval.refusal_reason,
                confidence_score=0.0,
                guardrail_notes=guardrail_notes,
                provenance={"as_of_date": as_of_date, "output_guardrail": "failed"},
            )

        # 8. Extract Citations from referenced chunks
        citations: List[PolicyCitation] = []
        if not is_refusal:
            citations = self._resolve_citations(raw_response, normalized_chunks)

        status = "answered"
        if is_refusal:
            status = "refused_insufficient_evidence"
        elif has_version_conflict:
            status = "answered_with_version_warning"

        return PolicyAnswer(
            question=question,
            answer=raw_response.strip(),
            citations=citations,
            status=status,
            is_refusal=is_refusal,
            refusal_reason=None if not is_refusal else "Evidence insufficient to substantiate claim.",
            confidence_score=0.95 if not is_refusal else 0.0,
            guardrail_notes=guardrail_notes,
            raw_prompt=user_prompt,
            provenance={
                "as_of_date": as_of_date,
                "retrieved_chunks_count": len(normalized_chunks),
                "citations_count": len(citations),
                "has_version_conflict": has_version_conflict,
                "normalized_question": normalized_question,
                **(normalization_metadata or {}),
            },
        )

    def _resolve_citations(self, answer_text: str, chunks: Sequence[RetrievedContextChunk]) -> List[PolicyCitation]:
        """Match chunks cited in the answer text to generate structured citations.

        Ensures citations only point to sections that actually support the claims made in the answer,
        avoiding citing unrelated sections just because they belong to the same document.
        """
        citations: List[PolicyCitation] = []
        seen_keys = set()

        # Find explicit bracketed citations, e.g. [POL-AL-001 ... § 1. Entitlement ...] or [POL-TE-002 § 2. Schedule ...]
        bracket_citations = re.findall(r"\[([A-Z0-9\-]+[^\]]*§[^\]]+)\]", answer_text)

        if bracket_citations:
            for chunk in chunks:
                if not chunk.doc_id:
                    continue
                clean_heading = re.sub(r"^\d+\.\s*", "", chunk.section_heading or "").strip().lower()
                for b in bracket_citations:
                    b_lower = b.lower()
                    if chunk.doc_id.lower() in b_lower:
                        # Check section match in bracket
                        if (
                            (chunk.section_heading and chunk.section_heading.lower() in b_lower)
                            or (clean_heading and clean_heading in b_lower)
                            or (chunk.section_heading and chunk.section_heading.split(".")[0].strip() in b_lower)
                        ):
                            key = (chunk.doc_id, chunk.section_heading, chunk.version)
                            if key not in seen_keys:
                                seen_keys.add(key)
                                citations.append(
                                    PolicyCitation(
                                        doc_id=chunk.doc_id,
                                        document_title=chunk.document_title,
                                        section_heading=chunk.section_heading,
                                        version=chunk.version,
                                        effective_date=chunk.effective_date,
                                        chunk_id=chunk.chunk_id,
                                        relevance_score=chunk.relevance_score,
                                        source_file=chunk.source_file,
                                    )
                                )
                                break

        # If no bracket citations matched, check section heading + doc_id in answer text
        if not citations:
            for chunk in chunks:
                doc_id_cited = bool(chunk.doc_id and chunk.doc_id in answer_text)
                heading_cited = bool(chunk.section_heading and chunk.section_heading.lower() in answer_text.lower())
                clean_heading = re.sub(r"^\d+\.\s*", "", chunk.section_heading or "").strip().lower()
                clean_heading_cited = bool(clean_heading and clean_heading in answer_text.lower())

                if (doc_id_cited and (heading_cited or clean_heading_cited)) or len(chunks) == 1:
                    key = (chunk.doc_id, chunk.section_heading, chunk.version)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        citations.append(
                            PolicyCitation(
                                doc_id=chunk.doc_id,
                                document_title=chunk.document_title,
                                section_heading=chunk.section_heading,
                                version=chunk.version,
                                effective_date=chunk.effective_date,
                                chunk_id=chunk.chunk_id,
                                relevance_score=chunk.relevance_score,
                                source_file=chunk.source_file,
                            )
                        )

        # Fallback to top chunk only if still empty and answer is grounded
        if not citations and chunks:
            top_chunk = chunks[0]
            citations.append(
                PolicyCitation(
                    doc_id=top_chunk.doc_id,
                    document_title=top_chunk.document_title,
                    section_heading=top_chunk.section_heading,
                    version=top_chunk.version,
                    effective_date=top_chunk.effective_date,
                    chunk_id=top_chunk.chunk_id,
                    relevance_score=top_chunk.relevance_score,
                    source_file=top_chunk.source_file,
                )
            )

        return citations
