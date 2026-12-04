"""
XLSX Document Parser for Enterprise Policy Copilot.

Extracts worksheets, tabular policy guidelines, compensation tables, and metadata
from Microsoft Excel (.xlsx) workbooks using pure standard library XML and zipfile.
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

# OpenXML Spreadsheet namespaces
SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NAMESPACES = {"s": SHEET_NS}


class XLSXParser(BaseParser):
    """Parser for Excel spreadsheets (.xlsx) containing policy tables and rules."""

    def parse(self, file_path: Union[str, Path], **kwargs: Any) -> ParsedDocument:
        """Parse an XLSX file into structured sections and metadata.

        Args:
            file_path: Path to the .xlsx file.
            **kwargs: Parser options.

        Returns:
            ParsedDocument containing metadata and semantic sections.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a valid XLSX or is unreadable.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"XLSX file not found: {file_path}")

        try:
            with zipfile.ZipFile(path, "r") as zf:
                shared_strings = self._load_shared_strings(zf)
                sheet_names = self._load_sheet_names(zf)
                sheets_data = self._load_sheets(zf, sheet_names, shared_strings)
        except zipfile.BadZipFile:
            raise ValueError(f"File '{path.name}' is corrupt or not a valid zip-based XLSX archive.")

        if not sheets_data:
            raise ValueError(f"No worksheet data found in '{path.name}'.")

        # Extract metadata from sheet content or dedicated Metadata/Info sheet
        metadata = self._extract_metadata(sheets_data, path)

        # Build DocumentSection per sheet or per table block within sheet
        sections = self._build_sections(sheets_data, metadata)

        raw_text = "\n\n".join(
            f"## {s.section_heading}\n{s.section_content}" for s in sections
        )

        return ParsedDocument(
            metadata=metadata,
            sections=sections,
            raw_text=raw_text,
        )

    def _load_shared_strings(self, zf: zipfile.ZipFile) -> List[str]:
        """Load the shared strings table from xl/sharedStrings.xml if present."""
        if "xl/sharedStrings.xml" not in zf.namelist():
            return []

        xml_bytes = zf.read("xl/sharedStrings.xml")
        root = ET.fromstring(xml_bytes)
        strings: List[str] = []
        for si in root.findall("s:si", NAMESPACES):
            # Text can be in <t> or inside rich text runs <r><t>
            texts = [t.text for t in si.findall(".//s:t", NAMESPACES) if t.text]
            strings.append("".join(texts))
        return strings

    def _load_sheet_names(self, zf: zipfile.ZipFile) -> List[Tuple[str, str]]:
        """Load sheet names and their corresponding target xml files from xl/workbook.xml."""
        if "xl/workbook.xml" not in zf.namelist():
            return [("Sheet1", "xl/worksheets/sheet1.xml")]

        xml_bytes = zf.read("xl/workbook.xml")
        root = ET.fromstring(xml_bytes)
        sheets: List[Tuple[str, str]] = []

        sheets_elem = root.find("s:sheets", NAMESPACES)
        if sheets_elem is not None:
            for idx, sheet in enumerate(sheets_elem.findall("s:sheet", NAMESPACES), start=1):
                name = sheet.attrib.get("name", f"Sheet{idx}")
                # Typical default path convention
                target = f"xl/worksheets/sheet{idx}.xml"
                sheets.append((name, target))
        return sheets

    def _load_sheets(
        self,
        zf: zipfile.ZipFile,
        sheet_info: List[Tuple[str, str]],
        shared_strings: List[str],
    ) -> List[Tuple[str, List[List[str]]]]:
        """Parse each worksheet XML into a 2D grid of cell strings."""
        sheets_data: List[Tuple[str, List[List[str]]]] = []

        for name, xml_path in sheet_info:
            if xml_path not in zf.namelist():
                # Try finding matching sheet file
                candidates = [n for n in zf.namelist() if n.startswith("xl/worksheets/sheet")]
                if candidates:
                    xml_path = candidates[0]
                else:
                    continue

            xml_bytes = zf.read(xml_path)
            root = ET.fromstring(xml_bytes)
            sheet_data = root.find("s:sheetData", NAMESPACES)
            if sheet_data is None:
                continue

            rows_matrix: List[List[str]] = []
            for row_elem in sheet_data.findall("s:row", NAMESPACES):
                row_cells: List[str] = []
                for c_elem in row_elem.findall("s:c", NAMESPACES):
                    cell_type = c_elem.attrib.get("t", "")
                    v_elem = c_elem.find("s:v", NAMESPACES)
                    val = ""
                    if v_elem is not None and v_elem.text:
                        raw_v = v_elem.text.strip()
                        if cell_type == "s":
                            # Shared string index
                            try:
                                idx = int(raw_v)
                                val = shared_strings[idx] if idx < len(shared_strings) else raw_v
                            except (ValueError, IndexError):
                                val = raw_v
                        elif cell_type == "inlineStr":
                            # Inline string
                            t_elem = c_elem.find(".//s:t", NAMESPACES)
                            if t_elem is not None and t_elem.text:
                                val = t_elem.text
                        else:
                            val = raw_v
                    row_cells.append(val)
                # Keep non-empty rows
                if any(c.strip() for c in row_cells):
                    rows_matrix.append(row_cells)

            if rows_matrix:
                sheets_data.append((name, rows_matrix))

        return sheets_data

    def _extract_metadata(
        self,
        sheets_data: List[Tuple[str, List[List[str]]]],
        path: Path,
    ) -> DocumentMetadata:
        """Extract metadata (doc_id, title, version, date) from sheet rows."""
        doc_id = ""
        version = "1.0"
        effective_date = ""
        document_title = path.stem.replace("_", " ").title()

        # Combine text across all sheets for metadata scanning
        all_cells: List[str] = []
        for _, rows in sheets_data:
            for r in rows[:10]:  # Scan top rows of each sheet
                all_cells.extend(r)

        combined_sample = " ".join(all_cells)

        # Doc ID
        doc_match = re.search(r"\b([A-Z]{2,4}-[A-Z0-9]{2,4}-\d{3,4})\b", combined_sample)
        if doc_match:
            doc_id = doc_match.group(1)
        else:
            doc_id = f"DOC-{path.stem.upper()[:12]}"

        # Version
        ver_match = re.search(r"\b(?:Version|v|Rev)\s*[:\.]?\s*(\d+(?:\.\d+)?)\b", combined_sample, re.IGNORECASE)
        if ver_match:
            version = ver_match.group(1)

        # Date
        date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", combined_sample)
        if date_match:
            effective_date = date_match.group(1)

        # Check for explicit Policy Title or Document label
        for text in all_cells:
            t_match = re.search(r"^(?:Policy\s*Title|Title|Document)\s*:\s*(.+)$", text, re.IGNORECASE)
            if t_match:
                document_title = t_match.group(1).strip()
                break

        return DocumentMetadata(
            doc_id=doc_id,
            document_title=document_title,
            version=version,
            effective_date=effective_date,
            file_type="xlsx",
            source_path=str(path),
        )

    def _build_sections(
        self,
        sheets_data: List[Tuple[str, List[List[str]]]],
        metadata: DocumentMetadata,
    ) -> List[DocumentSection]:
        """Convert each worksheet into a formatted DocumentSection."""
        sections: List[DocumentSection] = []

        for section_idx, (sheet_name, rows) in enumerate(sheets_data):
            if not rows:
                continue

            # Check if first row is a section title or header
            header = rows[0]
            # Format rows as Markdown table
            md_lines: List[str] = []
            max_cols = max(len(r) for r in rows)
            padded_header = header + [""] * (max_cols - len(header))
            md_lines.append("| " + " | ".join(padded_header) + " |")
            md_lines.append("| " + " | ".join(["---"] * max_cols) + " |")

            for r in rows[1:]:
                padded_row = r + [""] * (max_cols - len(r))
                md_lines.append("| " + " | ".join(padded_row) + " |")

            table_content = "\n".join(md_lines)

            # Section heading
            heading = sheet_name.strip()
            if heading.lower() in ("sheet1", "sheet2") and len(rows) > 0 and len(rows[0]) > 0:
                first_val = rows[0][0].strip()
                if first_val and len(first_val) < 60:
                    heading = first_val

            section = DocumentSection(
                section_heading=heading,
                section_content=f"Worksheet: {sheet_name}\n\n{table_content}",
                section_index=section_idx,
                tables=[{"sheet": sheet_name, "rows": rows}],
            )
            sections.append(section)

        return sections
