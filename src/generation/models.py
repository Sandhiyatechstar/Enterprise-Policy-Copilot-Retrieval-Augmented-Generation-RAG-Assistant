"""
Data Models for Answer Generation and Guardrails.

Enterprise Policy Copilot — Answer Generation Module (src/generation/models.py)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class PolicyCitation:
    """Represents a citation referencing a specific retrieved policy section or chunk."""

    doc_id: str
    document_title: str
    section_heading: str
    version: str = "1.0"
    effective_date: str = ""
    chunk_id: str = ""
    relevance_score: Optional[float] = None
    source_file: str = ""

    @property
    def citation_label(self) -> str:
        """Formatted inline or footnote citation string."""
        parts = [f"{self.doc_id}: {self.document_title}"]
        if self.section_heading:
            parts.append(f"§ {self.section_heading}")
        ver_date = []
        if self.version:
            ver_date.append(f"v{self.version}")
        if self.effective_date:
            ver_date.append(f"eff. {self.effective_date}")
        if ver_date:
            parts.append(f"({', '.join(ver_date)})")
        return " - ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Convert citation to dictionary representation."""
        return {
            "doc_id": self.doc_id,
            "document_title": self.document_title,
            "section_heading": self.section_heading,
            "version": self.version,
            "effective_date": self.effective_date,
            "chunk_id": self.chunk_id,
            "relevance_score": self.relevance_score,
            "source_file": self.source_file,
            "citation_label": self.citation_label,
        }


@dataclass
class PolicyAnswer:
    """Represents the grounded answer, citations, guardrail status, and provenance."""

    question: str
    answer: str
    citations: List[PolicyCitation] = field(default_factory=list)
    status: str = "answered"  # 'answered', 'refused_insufficient_evidence', 'refused_guardrail_violation', 'refused_conflicting_evidence'
    is_refusal: bool = False
    refusal_reason: Optional[str] = None
    confidence_score: float = 1.0
    guardrail_notes: List[str] = field(default_factory=list)
    raw_prompt: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert policy answer to structured dictionary."""
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "status": self.status,
            "is_refusal": self.is_refusal,
            "refusal_reason": self.refusal_reason,
            "confidence_score": self.confidence_score,
            "guardrail_notes": self.guardrail_notes,
            "provenance": self.provenance,
        }

    def formatted_answer(self) -> str:
        """Render the complete answer accompanied by citations footnotes."""
        if not self.citations:
            return self.answer

        lines = [self.answer, "", "### Sources and Citations:"]
        for idx, cite in enumerate(self.citations, start=1):
            lines.append(f"[{idx}] {cite.citation_label}")

        return "\n".join(lines)


@dataclass
class RetrievedContextChunk:
    """Normalized representation of a retrieved policy chunk passed to the generator."""

    chunk_id: str
    chunk_text: str
    doc_id: str
    document_title: str
    section_heading: str
    version: str = "1.0"
    effective_date: str = ""
    relevance_score: Optional[float] = None
    rank: int = 1
    owner: str = ""
    status: str = "active"
    is_active_version: bool = True
    source_file: str = ""
    raw_metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_rank: int = 1) -> RetrievedContextChunk:
        """Construct a normalized chunk object from retrieval pipeline output."""
        meta = data.get("metadata", {})
        if not isinstance(meta, dict):
            meta = {}

        chunk_id = str(data.get("chunk_id") or meta.get("chunk_id") or "")
        chunk_text = str(data.get("chunk_text") or meta.get("chunk_text") or "")
        doc_id = str(data.get("doc_id") or meta.get("doc_id") or "DOC-UNKNOWN")
        doc_title = str(data.get("document_title") or meta.get("document_title") or "")
        sec_heading = str(data.get("section_heading") or meta.get("section_heading") or "")
        version = str(data.get("version") or meta.get("version") or "1.0")
        eff_date = str(data.get("effective_date") or meta.get("effective_date") or meta.get("effective_from") or "")
        score = data.get("rrf_score") or data.get("rerank_score") or data.get("score")
        rank = int(data.get("rank") or default_rank)
        owner = str(data.get("owner") or meta.get("owner") or "")
        status = str(data.get("status") or meta.get("status") or "active")
        is_active = bool(data.get("is_active_version", meta.get("is_active_version", True)))
        src_file = str(data.get("source_file") or meta.get("source_file") or "")

        return cls(
            chunk_id=chunk_id,
            chunk_text=chunk_text,
            doc_id=doc_id,
            document_title=doc_title,
            section_heading=sec_heading,
            version=version,
            effective_date=eff_date,
            relevance_score=float(score) if score is not None else None,
            rank=rank,
            owner=owner,
            status=status,
            is_active_version=is_active,
            source_file=src_file,
            raw_metadata=dict(meta),
        )
