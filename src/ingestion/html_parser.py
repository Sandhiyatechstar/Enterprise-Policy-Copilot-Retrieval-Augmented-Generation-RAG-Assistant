"""
HTML Document Parser for Enterprise Policy Copilot.

Extracts text, metadata, headings, paragraphs, and tables from HTML policy documents.
Cleans irrelevant page boilerplate (scripts, styles, nav, headers, footers, asides).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from bs4 import BeautifulSoup, Comment, Tag  # type: ignore

from src.ingestion.base import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    ParsedDocument,
)


class HTMLParser(BaseParser):
    """Parser for HTML policy documents and web-based policy portals."""

    # Unwanted HTML elements to strip completely
    STRIP_TAGS = {
        "script",
        "style",
        "nav",
        "header",
        "footer",
        "aside",
        "noscript",
        "svg",
        "form",
        "iframe",
        "button",
        "input",
    }

    def parse(self, file_path: Union[str, Path], **kwargs: Any) -> ParsedDocument:
        """Parse an HTML file into structured sections and metadata.

        Args:
            file_path: Path to the HTML file.
            **kwargs: Parser options.

        Returns:
            ParsedDocument containing metadata and semantic sections.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is unreadable.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"HTML file not found: {file_path}")

        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = path.read_text(encoding="latin-1")

        soup = BeautifulSoup(content, "html.parser")

        # 1. Extract metadata from <meta> and <title> before stripping
        metadata = self._extract_metadata(soup, path)

        # 2. Remove comments and non-content elements
        for comment in soup.find_all(string=lambda s: isinstance(s, Comment)):
            comment.extract()

        for tag_name in self.STRIP_TAGS:
            for element in soup.find_all(tag_name):
                element.decompose()

        # Find main content container if present, else fallback to body
        main_container = soup.find("main") or soup.find("article") or soup.find("div", class_=re.compile(r"content|policy|main", re.I)) or soup.body or soup

        # 3. Traverse elements in document order and build sections
        sections = self._build_sections(main_container)

        raw_text = "\n\n".join(
            f"## {s.section_heading}\n{s.section_content}" for s in sections
        )

        return ParsedDocument(
            metadata=metadata,
            sections=sections,
            raw_text=raw_text,
        )

    def _extract_metadata(self, soup: BeautifulSoup, path: Path) -> DocumentMetadata:
        """Extract doc_id, title, version, and effective date from HTML tags."""
        doc_id = ""
        version = "1.0"
        effective_date = ""
        document_title = path.stem.replace("_", " ").title()

        # Title from <title> or <h1>
        title_tag = soup.find("title")
        if title_tag and title_tag.get_text().strip():
            document_title = title_tag.get_text().strip()
        else:
            h1 = soup.find("h1")
            if h1 and h1.get_text().strip():
                document_title = h1.get_text().strip()

        # Check meta tags
        for meta in soup.find_all("meta"):
            name = (meta.get("name") or meta.get("property") or "").lower()
            val = (meta.get("content") or "").strip()
            if not val:
                continue

            if name in ("doc_id", "doc-id", "policy-id", "id"):
                doc_id = val
            elif name in ("version", "doc-version", "revision"):
                version = val
            elif name in ("effective_date", "effective-date", "date", "published"):
                effective_date = val
            elif name in ("title", "policy-title") and not title_tag:
                document_title = val

        # Fallback regex search in entire text
        text_sample = soup.get_text()[:2000]
        if not doc_id:
            m = re.search(r"\b([A-Z]{2,4}-[A-Z0-9]{2,4}-\d{3,4})\b", text_sample)
            if m:
                doc_id = m.group(1)
            else:
                doc_id = f"DOC-{path.stem.upper()[:12]}"

        if not effective_date:
            m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text_sample)
            if m_date:
                effective_date = m_date.group(1)

        if version == "1.0":
            m_ver = re.search(r"\b(?:Version|v)\s*[:\.]?\s*(\d+(?:\.\d+)?)\b", text_sample, re.IGNORECASE)
            if m_ver:
                version = m_ver.group(1)

        return DocumentMetadata(
            doc_id=doc_id,
            document_title=document_title,
            version=version,
            effective_date=effective_date,
            file_type="html",
            source_path=str(path),
        )

    def _build_sections(self, container: Tag) -> List[DocumentSection]:
        """Group elements by headings (h1, h2, h3, h4) into semantic sections."""
        sections: List[DocumentSection] = []
        current_heading = "Overview"
        current_blocks: List[str] = []
        current_tables: List[Dict[str, Any]] = []
        section_idx = 0

        # Traverse immediate block elements
        for child in container.descendants:
            if not isinstance(child, Tag):
                continue

            tag_name = child.name.lower()

            if tag_name in ("h1", "h2", "h3", "h4", "h5"):
                heading_text = child.get_text().strip()
                if not heading_text:
                    continue

                # Flush prior section
                if current_blocks or current_tables:
                    content = "\n\n".join(current_blocks).strip()
                    if content:
                        sections.append(
                            DocumentSection(
                                section_heading=current_heading,
                                section_content=content,
                                section_index=section_idx,
                                tables=list(current_tables),
                            )
                        )
                        section_idx += 1
                    current_blocks = []
                    current_tables = []

                current_heading = heading_text

            elif tag_name == "p":
                p_text = child.get_text().strip()
                if p_text and p_text not in current_blocks:
                    # Avoid duplicated nested text
                    current_blocks.append(p_text)

            elif tag_name in ("ul", "ol"):
                items = [li.get_text().strip() for li in child.find_all("li", recursive=False) if li.get_text().strip()]
                if items:
                    list_str = "\n".join(f"- {it}" for it in items)
                    current_blocks.append(list_str)

            elif tag_name == "table":
                tbl_text, tbl_matrix = self._parse_html_table(child)
                if tbl_text:
                    current_blocks.append(tbl_text)
                    current_tables.append({"rows": tbl_matrix})

        # Flush final section
        if current_blocks or current_tables:
            content = "\n\n".join(current_blocks).strip()
            if content:
                sections.append(
                    DocumentSection(
                        section_heading=current_heading,
                        section_content=content,
                        section_index=section_idx,
                        tables=list(current_tables),
                    )
                )

        if not sections:
            # Fallback if no headings were present
            plain = container.get_text(separator="\n\n").strip()
            sections.append(
                DocumentSection(
                    section_heading="General Policy Information",
                    section_content=plain,
                    section_index=0,
                )
            )

        return sections

    def _parse_html_table(self, table_tag: Tag) -> Tuple[str, List[List[str]]]:
        """Convert an HTML <table> into Markdown table format and 2D matrix."""
        matrix: List[List[str]] = []
        for tr in table_tag.find_all("tr"):
            cells = [td.get_text().strip().replace("\n", " ") for td in tr.find_all(["td", "th"])]
            if any(cells):
                matrix.append(cells)

        if not matrix:
            return "", []

        md_lines = []
        header = matrix[0]
        md_lines.append("| " + " | ".join(header) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in matrix[1:]:
            padded = row + [""] * (len(header) - len(row))
            md_lines.append("| " + " | ".join(padded[:len(header)]) + " |")

        return "\n".join(md_lines), matrix
