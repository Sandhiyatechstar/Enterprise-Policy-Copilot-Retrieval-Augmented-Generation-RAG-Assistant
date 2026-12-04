"""
DOCX Document Parser for Enterprise Policy Copilot.

Extracts text, section headings, paragraphs, and tables from Microsoft Word (.docx) documents.
Uses standard library zipfile and xml.etree.ElementTree for zero-dependency local execution.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.ingestion.base import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    ParsedDocument,
)

# OpenXML namespaces
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NAMESPACES = {"w": W_NS}


class DOCXParser(BaseParser):
    """Parser for DOCX policy documents."""

    def parse(self, file_path: Union[str, Path], **kwargs: Any) -> ParsedDocument:
        """Parse a DOCX file into structured sections and metadata.

        Args:
            file_path: Path to .docx file.
            **kwargs: Parser options.

        Returns:
            ParsedDocument containing metadata and semantic sections.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a valid DOCX or is unreadable.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"DOCX file not found: {file_path}")

        try:
            with zipfile.ZipFile(path, "r") as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ValueError(f"File '{path.name}' is not a valid DOCX document (missing word/document.xml).")
                doc_xml_bytes = zf.read("word/document.xml")
        except zipfile.BadZipFile:
            raise ValueError(f"File '{path.name}' is corrupt or not a valid zip-based DOCX archive.")

        # Parse document XML
        root = ET.fromstring(doc_xml_bytes)
        body = root.find("w:body", NAMESPACES)
        if body is None:
            raise ValueError(f"No body element found in '{path.name}'.")

        # Iterate through elements in document order (paragraphs and tables)
        elements_data: List[Tuple[str, str, Dict[str, Any]]] = []
        # Types: ('heading', text, {'level': int}), ('paragraph', text, {}), ('table', text, {'table_data': list})

        for child in body:
            tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if tag == "p":
                # Paragraph
                p_text, p_style = self._parse_paragraph(child)
                if not p_text.strip():
                    continue

                if self._is_heading_style(p_style, p_text):
                    elements_data.append(("heading", p_text.strip(), {"style": p_style}))
                else:
                    elements_data.append(("paragraph", p_text.strip(), {}))

            elif tag == "tbl":
                # Table
                tbl_text, tbl_rows = self._parse_table(child)
                if tbl_text.strip():
                    elements_data.append(("table", tbl_text.strip(), {"rows": tbl_rows}))

        # Reconstruct full text and extract metadata
        full_text = "\n\n".join(e[1] for e in elements_data)
        metadata = self._extract_metadata(full_text, path)

        # Segment into sections
        sections = self._build_sections(elements_data, metadata)

        return ParsedDocument(
            metadata=metadata,
            sections=sections,
            raw_text=full_text,
        )

    def _parse_paragraph(self, p_elem: ET.Element) -> Tuple[str, str]:
        """Extract combined text and style from a paragraph element."""
        style = ""
        p_pr = p_elem.find("w:pPr", NAMESPACES)
        if p_pr is not None:
            p_style = p_pr.find("w:pStyle", NAMESPACES)
            if p_style is not None:
                style = p_style.attrib.get(f"{{{W_NS}}}val", "")

        # Extract all text runs (w:t)
        texts: List[str] = []
        for t_elem in p_elem.findall(".//w:t", NAMESPACES):
            if t_elem.text:
                texts.append(t_elem.text)

        return "".join(texts), style

    def _parse_table(self, tbl_elem: ET.Element) -> Tuple[str, List[List[str]]]:
        """Parse table element into markdown representation and structured matrix."""
        rows: List[List[str]] = []
        for tr in tbl_elem.findall("w:tr", NAMESPACES):
            row_cells: List[str] = []
            for tc in tr.findall("w:tc", NAMESPACES):
                cell_texts = []
                for t in tc.findall(".//w:t", NAMESPACES):
                    if t.text:
                        cell_texts.append(t.text.strip())
                row_cells.append(" ".join(cell_texts).strip())
            if any(row_cells):
                rows.append(row_cells)

        if not rows:
            return "", []

        # Convert to Markdown table format
        md_lines = []
        header = rows[0]
        md_lines.append("| " + " | ".join(header) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for r in rows[1:]:
            # Pad row if uneven
            padded = r + [""] * (len(header) - len(r))
            md_lines.append("| " + " | ".join(padded[:len(header)]) + " |")

        return "\n".join(md_lines), rows

    def _is_heading_style(self, style: str, text: str) -> bool:
        """Determine if paragraph represents a section heading."""
        style_lower = style.lower()
        if any(h in style_lower for h in ("heading", "title", "subtitle")):
            return True

        stripped = text.strip()
        # Numbered headings: "1. Scope", "Section 2: Eligibility"
        if re.match(r"^(?:Section\s+\d+|[0-9]+(?:\.[0-9]+)*)\.?\s+[A-Z]", stripped):
            return True

        # All-caps line with reasonable length
        if stripped.isupper() and 4 <= len(stripped) <= 60 and not stripped.endswith("."):
            return True

        return False

    def _extract_metadata(self, text: str, path: Path) -> DocumentMetadata:
        """Extract policy metadata (doc_id, title, version, date) from text."""
        doc_id = ""
        version = "1.0"
        effective_date = ""
        document_title = path.stem.replace("_", " ").title()

        # Doc ID
        doc_match = re.search(r"\b([A-Z]{2,4}-[A-Z0-9]{2,4}-\d{3,4})\b", text)
        if doc_match:
            doc_id = doc_match.group(1)
        else:
            doc_id = f"DOC-{path.stem.upper()[:12]}"

        # Version
        ver_match = re.search(r"\b(?:Version|v|Rev|Revision)\s*[:\.]?\s*(\d+(?:\.\d+)?)\b", text, re.IGNORECASE)
        if ver_match:
            version = ver_match.group(1)

        # Date
        date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
        if date_match:
            effective_date = date_match.group(1)
        else:
            date_match2 = re.search(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b", text, re.IGNORECASE)
            if date_match2:
                effective_date = date_match2.group(0)

        # Title
        title_match = re.search(r"^(?:Policy\s*Title|Title|Document)\s*:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
        if title_match:
            document_title = title_match.group(1).strip()
        else:
            first_lines = [l.strip() for l in text.splitlines() if l.strip()]
            if first_lines and len(first_lines[0]) < 80:
                document_title = first_lines[0]

        return DocumentMetadata(
            doc_id=doc_id,
            document_title=document_title,
            version=version,
            effective_date=effective_date,
            file_type="docx",
            source_path=str(path),
        )

    def _build_sections(
        self,
        elements_data: List[Tuple[str, str, Dict[str, Any]]],
        metadata: DocumentMetadata,
    ) -> List[DocumentSection]:
        """Group elements by headings into DocumentSection objects."""
        sections: List[DocumentSection] = []
        current_heading = "Overview"
        current_content: List[str] = []
        current_tables: List[Dict[str, Any]] = []
        section_idx = 0

        for elem_type, text, extra in elements_data:
            if elem_type == "heading":
                # Check if heading is just metadata label
                if re.match(r"^(?:Version|Effective Date|Doc ID|Author)\s*:", text, re.IGNORECASE):
                    current_content.append(text)
                    continue

                if current_content or current_tables:
                    content_str = "\n\n".join(current_content).strip()
                    if content_str:
                        sections.append(
                            DocumentSection(
                                section_heading=current_heading,
                                section_content=content_str,
                                section_index=section_idx,
                                tables=list(current_tables),
                            )
                        )
                        section_idx += 1
                    current_content = []
                    current_tables = []
                current_heading = text
            elif elem_type == "paragraph":
                current_content.append(text)
            elif elem_type == "table":
                current_content.append(text)
                current_tables.append({"rows": extra.get("rows", [])})

        if current_content or current_tables:
            content_str = "\n\n".join(current_content).strip()
            if content_str:
                sections.append(
                    DocumentSection(
                        section_heading=current_heading,
                        section_content=content_str,
                        section_index=section_idx,
                        tables=list(current_tables),
                    )
                )

        if not sections:
            sections.append(
                DocumentSection(
                    section_heading="General Policy Information",
                    section_content="\n\n".join(e[1] for e in elements_data).strip(),
                    section_index=0,
                )
            )

        return sections
