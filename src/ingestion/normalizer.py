"""
Document Normalizer for Enterprise Policy Copilot.

Converts intermediate ParsedDocument representations into structured policy section
dictionaries strictly matching the input contract expected by PolicyRetrieverPipeline.build_index().
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from src.ingestion.base import ParsedDocument


def convert_to_policy_sections(
    parsed_doc: ParsedDocument,
    override_doc_id: str = "",
    override_title: str = "",
    override_version: str = "",
    override_effective_date: str = "",
) -> List[Dict[str, Any]]:
    """Convert a ParsedDocument into a list of normalized policy section dictionaries.

    Output Schema strictly conforms to PolicyRetrieverPipeline.build_index():
        - doc_id (str): Unique document identifier (e.g. 'POL-AL-001')
        - document_title (str): Title of the policy document
        - section_heading (str): Heading of the individual section
        - section_content (str): Text content and tabular representations of the section
        - version (str): Version number string (e.g. '2.1')
        - effective_date (str): Effective date string (e.g. '2025-01-15')

    Args:
        parsed_doc: ParsedDocument instance produced by any parser.
        override_doc_id: Optional doc_id override.
        override_title: Optional title override.
        override_version: Optional version override.
        override_effective_date: Optional effective date override.

    Returns:
        List of section dictionaries ready for indexing by PolicyRetrieverPipeline.

    Raises:
        ValueError: If parsed_doc has no sections or is empty.
    """
    if not isinstance(parsed_doc, ParsedDocument):
        raise ValueError(f"Expected ParsedDocument instance, got {type(parsed_doc)}")

    meta = parsed_doc.metadata

    doc_id = (override_doc_id or meta.doc_id or "DOC-UNKNOWN").strip()
    document_title = (override_title or meta.document_title or "Untitled Policy").strip()
    version = (override_version or meta.version or "1.0").strip()
    effective_date = (override_effective_date or meta.effective_date or "").strip()

    policy_sections: List[Dict[str, Any]] = []

    for idx, sec in enumerate(parsed_doc.sections):
        raw_heading = sec.section_heading.strip() if sec.section_heading else f"Section {idx + 1}"
        raw_content = sec.section_content.strip()

        if not raw_content:
            continue

        # Clean consecutive newlines and extra whitespaces while preserving paragraphs
        normalized_content = re.sub(r"[ \t]+", " ", raw_content)
        normalized_content = re.sub(r"\n{3,}", "\n\n", normalized_content)

        section_dict: Dict[str, Any] = {
            "doc_id": doc_id,
            "document_title": document_title,
            "section_heading": raw_heading,
            "section_content": normalized_content,
            "version": version,
            "effective_date": effective_date,
        }
        policy_sections.append(section_dict)

    if not policy_sections:
        # Fallback to single section if raw text is available
        if parsed_doc.raw_text.strip():
            policy_sections.append(
                {
                    "doc_id": doc_id,
                    "document_title": document_title,
                    "section_heading": "General Policy Information",
                    "section_content": parsed_doc.raw_text.strip(),
                    "version": version,
                    "effective_date": effective_date,
                }
            )
        else:
            raise ValueError(f"ParsedDocument for '{meta.source_path}' contains zero extractable content.")

    return policy_sections
