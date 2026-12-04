"""
PDF Document Parser with Pluggable OCR Support.

Extracts text, metadata, and structured sections from PDF policy documents.
Automatically detects scanned PDFs and invokes a pluggable local OCR engine.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.ingestion.base import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    ParsedDocument,
)
from src.ingestion.ocr import BaseOCREngine, is_scanned_pdf


class PDFParser(BaseParser):
    """Parser for native and scanned PDF policy documents."""

    def __init__(self, ocr_engine: Optional[BaseOCREngine] = None) -> None:
        """Initialize PDFParser.

        Args:
            ocr_engine: Optional pluggable OCR engine for scanned documents.
        """
        self.ocr_engine = ocr_engine

    def parse(self, file_path: Union[str, Path], **kwargs: Any) -> ParsedDocument:
        """Parse a PDF document into a structured ParsedDocument.

        Args:
            file_path: Path to the target PDF file.
            **kwargs: Optional parser arguments (ocr_engine, min_chars_per_page).

        Returns:
            ParsedDocument containing metadata and semantic sections.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a valid PDF or is unreadable.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        ocr_engine = kwargs.get("ocr_engine", self.ocr_engine)
        raw_bytes = path.read_bytes()

        if not raw_bytes.startswith(b"%PDF-"):
            raise ValueError(f"File '{path.name}' is not a valid PDF (missing %PDF- header).")

        # 1. Attempt native text extraction
        extracted_text, page_count = self._extract_native_text(raw_bytes)

        # 2. Check if document is scanned (empty or low text density)
        min_chars = kwargs.get("min_chars_per_page", 40)
        is_scanned = is_scanned_pdf(extracted_text, page_count=page_count, min_chars_per_page=min_chars)

        if is_scanned:
            if ocr_engine is not None:
                # Pluggable local OCR invocation
                ocr_text = ocr_engine.extract_text(raw_bytes)
                if ocr_text.strip():
                    extracted_text = ocr_text.strip()
            else:
                # If no OCR engine provided, retain whatever native text was found or emit warning
                pass

        if not extracted_text.strip():
            # Return document with empty content or minimal fallback
            extracted_text = "No extractable text found in PDF document."

        # 3. Extract metadata (doc_id, title, version, date)
        metadata = self._extract_metadata(extracted_text, path)

        # 4. Segment into semantic sections
        sections = self._segment_into_sections(extracted_text, metadata)

        return ParsedDocument(
            metadata=metadata,
            sections=sections,
            raw_text=extracted_text,
        )

    def _extract_native_text(self, raw_bytes: bytes) -> Tuple[str, int]:
        """Extract text from uncompressed and FlateDecode streams in PDF bytes."""
        # Try importing pypdf if available in environment
        try:
            import pypdf  # type: ignore
            from io import BytesIO

            reader = pypdf.PdfReader(BytesIO(raw_bytes))
            pages_text = []
            for page in reader.pages:
                txt = page.extract_text() or ""
                pages_text.append(txt)
            return "\n\n".join(pages_text).strip(), len(reader.pages)
        except Exception:
            pass

        # Robust pure-Python PDF stream decompressor & text extractor
        page_count = max(1, len(re.findall(rb"/Type\s*/Page\b", raw_bytes)))
        stream_matches = re.finditer(rb"stream[\r\n]+(.*?)[\r\n]+endstream", raw_bytes, re.DOTALL)
        extracted_chunks: List[str] = []

        for match in stream_matches:
            stream_data = match.group(1)
            # Try decompression
            decompressed: Optional[bytes] = None
            try:
                decompressed = zlib.decompress(stream_data)
            except Exception:
                try:
                    # Raw inflate without header
                    decompressed = zlib.decompress(stream_data, -zlib.MAX_WBITS)
                except Exception:
                    decompressed = stream_data

            if decompressed:
                # Extract text inside Tj and TJ operators
                text = self._extract_text_from_pdf_stream(decompressed)
                if text:
                    extracted_chunks.append(text)

        full_text = "\n\n".join(extracted_chunks).strip()
        return full_text, page_count

    def _extract_text_from_pdf_stream(self, stream: bytes) -> str:
        """Parse PDF text operators (Tj, TJ) from decompressed content stream."""
        lines: List[str] = []
        # Pattern 1: (Text) Tj
        for m in re.finditer(rb"\((.*?)\)\s*Tj", stream):
            try:
                lines.append(m.group(1).decode("utf-8", errors="ignore"))
            except Exception:
                pass

        # Pattern 2: [(Text) -10 (More)] TJ
        for m in re.finditer(rb"\[(.*?)\]\s*TJ", stream):
            tj_content = m.group(1)
            parts = re.findall(rb"\((.*?)\)", tj_content)
            joined = "".join(p.decode("utf-8", errors="ignore") for p in parts)
            if joined.strip():
                lines.append(joined)

        return "\n".join(lines)

    def _extract_metadata(self, text: str, path: Path) -> DocumentMetadata:
        """Detect doc_id, title, version, and effective date from text patterns."""
        doc_id = ""
        version = "1.0"
        effective_date = ""
        document_title = path.stem.replace("_", " ").title()

        # Doc ID pattern (e.g. POL-HR-001, POL-AL-001, SEC-IT-002)
        doc_id_match = re.search(r"\b([A-Z]{2,4}-[A-Z0-9]{2,4}-\d{3,4})\b", text)
        if doc_id_match:
            doc_id = doc_id_match.group(1)
        else:
            doc_id = f"DOC-{path.stem.upper()[:12]}"

        # Version pattern (e.g. Version 2.1, v1.3, Rev 3)
        ver_match = re.search(r"\b(?:Version|v|Rev|Revision)\s*[:\.]?\s*(\d+(?:\.\d+)?)\b", text, re.IGNORECASE)
        if ver_match:
            version = ver_match.group(1)

        # Date pattern (YYYY-MM-DD or Month DD, YYYY)
        date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
        if date_match:
            effective_date = date_match.group(1)
        else:
            date_match2 = re.search(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b", text, re.IGNORECASE)
            if date_match2:
                effective_date = date_match2.group(0)

        # Title pattern (first non-empty line or explicit Title: line)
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
            file_type="pdf",
            source_path=str(path),
        )

    def _segment_into_sections(self, text: str, metadata: DocumentMetadata) -> List[DocumentSection]:
        """Segment raw text into semantic sections using headings and numbered titles."""
        lines = [l.rstrip() for l in text.splitlines()]
        sections: List[DocumentSection] = []
        current_heading = "Overview"
        current_content_lines: List[str] = []
        section_idx = 0

        # Heading detection regex
        heading_pattern = re.compile(
            r"^(?:"
            r"(?:Section\s+\d+|[0-9]+(?:\.[0-9]+)*)\.?\s+[A-Z][A-Za-z0-9\s,\-\(\)]+"  # "1. Eligibility", "Section 2: ..."
            r"|[A-Z][A-Z0-9\s,\-\(\)]{3,50}$"  # "ELIGIBILITY AND ENTITLEMENT"
            r"|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s*:"  # "Scope and Applicability:"
            r")"
        )

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue

            # Check if this line is a heading candidate
            is_heading = bool(heading_pattern.match(stripped)) and len(stripped) < 70
            # Exclude metadata lines from being headings
            if re.match(r"^(?:Version|Effective Date|Doc ID|Date|Author)\s*:", stripped, re.IGNORECASE):
                is_heading = False

            if is_heading:
                # Flush previous section
                if current_content_lines:
                    content_str = " ".join(current_content_lines).strip()
                    if content_str:
                        sections.append(
                            DocumentSection(
                                section_heading=current_heading,
                                section_content=content_str,
                                section_index=section_idx,
                            )
                        )
                        section_idx += 1
                    current_content_lines = []
                current_heading = stripped.rstrip(":")
            else:
                current_content_lines.append(stripped)

        # Flush final section
        if current_content_lines:
            content_str = " ".join(current_content_lines).strip()
            if content_str:
                sections.append(
                    DocumentSection(
                        section_heading=current_heading,
                        section_content=content_str,
                        section_index=section_idx,
                    )
                )

        if not sections:
            sections.append(
                DocumentSection(
                    section_heading="General Policy Information",
                    section_content=text.strip(),
                    section_index=0,
                )
            )

        return sections
