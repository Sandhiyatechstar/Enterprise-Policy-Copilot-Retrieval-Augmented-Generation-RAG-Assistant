"""
Unit and Integration Tests for Document Ingestion and OCR Module
(src/ingestion/).

Tests:
1. File type detection via magic bytes and extensions.
2. Meaningful error handling for missing, invalid, or unsupported files.
3. HTML parser: boilerplate stripping (scripts, nav, header, footer), headings, tables, metadata.
4. DOCX parser: paragraphs, headings, tables, metadata.
5. XLSX parser: worksheets, shared strings, tables, metadata.
6. PDF parser: native text extraction, metadata, sections.
7. Pluggable OCR: scanned PDF detection and MockOCREngine invocation.
8. Document normalizer: schema adherence and field validation.
9. Ingestion Pipeline: single file, directory ingestion, and direct handoff to PolicyRetrieverPipeline.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

from src.ingestion.base import (
    DocumentMetadata,
    DocumentSection,
    ParsedDocument,
    detect_file_type,
)
from src.ingestion.docx_parser import DOCXParser
from src.ingestion.html_parser import HTMLParser
from src.ingestion.normalizer import convert_to_policy_sections
from src.ingestion.ocr import MockOCREngine, is_scanned_pdf
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.pipeline import DocumentIngestionPipeline
from src.ingestion.xlsx_parser import XLSXParser
from src.retrieval.pipeline import PolicyRetrieverPipeline


class MockEmbeddingModel:
    """Fast deterministic mock embedding model for retrieval verification."""

    def __init__(self, dimension: int = 16):
        self.dim = dimension

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences, **kwargs):
        import numpy as np
        if isinstance(sentences, str):
            sentences = [sentences]
        embeddings = []
        for s in sentences:
            rng = np.random.default_rng(seed=abs(hash(s)) % (2**31))
            vec = rng.standard_normal(self.dim).astype(np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        return np.array(embeddings, dtype=np.float32)


class TestFileTypeDetection(unittest.TestCase):
    """Test suite for file type detection and validation."""

    def setUp(self):
        self.fixtures_dir = Path("data/sample/fixtures")

    def test_detect_html(self):
        """Detects HTML from file."""
        html_path = self.fixtures_dir / "sample_remote_work_policy.html"
        self.assertEqual(detect_file_type(html_path), "html")

    def test_detect_docx(self):
        """Detects DOCX from file."""
        docx_path = self.fixtures_dir / "sample_expense_policy.docx"
        self.assertEqual(detect_file_type(docx_path), "docx")

    def test_detect_xlsx(self):
        """Detects XLSX from file."""
        xlsx_path = self.fixtures_dir / "sample_salary_bands.xlsx"
        self.assertEqual(detect_file_type(xlsx_path), "xlsx")

    def test_detect_pdf(self):
        """Detects PDF from file."""
        pdf_path = self.fixtures_dir / "sample_security_policy.pdf"
        self.assertEqual(detect_file_type(pdf_path), "pdf")

    def test_missing_file_raises_file_not_found(self):
        """Non-existent file raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            detect_file_type("non_existent_file.xyz")

    def test_unsupported_file_raises_value_error(self):
        """Unsupported file type raises ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".unsupported", delete=False) as tmp:
            tmp.write(b"random binary data 1234567890")
            tmp_path = tmp.name

        try:
            with self.assertRaises(ValueError) as ctx:
                detect_file_type(tmp_path)
            self.assertIn("Unsupported", str(ctx.exception))
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class TestHTMLParser(unittest.TestCase):
    """Test suite for HTML parser."""

    def setUp(self):
        self.parser = HTMLParser()
        self.html_path = Path("data/sample/fixtures/sample_remote_work_policy.html")

    def test_parse_html_sections_and_metadata(self):
        """Parses HTML document into sections with extracted metadata."""
        parsed = self.parser.parse(self.html_path)

        self.assertIsInstance(parsed, ParsedDocument)
        self.assertEqual(parsed.metadata.doc_id, "POL-RW-001")
        self.assertEqual(parsed.metadata.document_title, "Remote Work Policy")
        self.assertEqual(parsed.metadata.version, "2.0")
        self.assertEqual(parsed.metadata.effective_date, "2025-02-01")

        # Verify sections extracted
        self.assertGreaterEqual(len(parsed.sections), 3)
        headings = [s.section_heading for s in parsed.sections]
        self.assertTrue(any("Scope" in h for h in headings))
        self.assertTrue(any("Core Working Hours" in h for h in headings))
        self.assertTrue(any("Equipment" in h for h in headings))

    def test_stripping_boilerplate(self):
        """Ensures scripts, nav, and header elements are removed."""
        parsed = self.parser.parse(self.html_path)
        raw = parsed.raw_text

        self.assertNotIn("Analytics tracker script", raw)
        self.assertNotIn("Internal Company Header", raw)
        self.assertNotIn("/policies", raw)

    def test_table_extraction_in_html(self):
        """Verifies table conversion into markdown within section content."""
        parsed = self.parser.parse(self.html_path)
        equip_sec = next(s for s in parsed.sections if "Equipment" in s.section_heading)

        self.assertIn("| Item Category | Allowance Cap | Frequency |", equip_sec.section_content)
        self.assertIn("External Monitor and Dock", equip_sec.section_content)
        self.assertGreater(len(equip_sec.tables), 0)


class TestDOCXParser(unittest.TestCase):
    """Test suite for DOCX parser."""

    def setUp(self):
        self.parser = DOCXParser()
        self.docx_path = Path("data/sample/fixtures/sample_expense_policy.docx")

    def test_parse_docx_sections_and_metadata(self):
        """Parses DOCX document into headings, paragraphs, and tables."""
        parsed = self.parser.parse(self.docx_path)

        self.assertEqual(parsed.metadata.doc_id, "POL-TE-002")
        self.assertEqual(parsed.metadata.version, "1.5")
        self.assertEqual(parsed.metadata.effective_date, "2025-03-15")
        self.assertIn("Expense", parsed.metadata.document_title)

        self.assertGreaterEqual(len(parsed.sections), 3)
        headings = [s.section_heading for s in parsed.sections]
        self.assertTrue(any("Meal Per Diem" in h for h in headings))
        self.assertTrue(any("Expense Reimbursement" in h for h in headings))

    def test_table_extraction_in_docx(self):
        """Verifies table rows in DOCX are properly converted into Markdown."""
        parsed = self.parser.parse(self.docx_path)
        table_sec = next(s for s in parsed.sections if "Expense Reimbursement" in s.section_heading)

        self.assertIn("| Expense Type | Daily Limit | Receipt Required |", table_sec.section_content)
        self.assertIn("Breakfast", table_sec.section_content)
        self.assertIn("$20.00", table_sec.section_content)
        self.assertGreater(len(table_sec.tables), 0)

    def test_corrupt_docx_raises_value_error(self):
        """Corrupt DOCX archive raises ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
            tmp.write(b"PK\x03\x04corrupt_zip_content")
            tmp_path = tmp.name

        try:
            with self.assertRaises(ValueError):
                self.parser.parse(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class TestXLSXParser(unittest.TestCase):
    """Test suite for XLSX parser."""

    def setUp(self):
        self.parser = XLSXParser()
        self.xlsx_path = Path("data/sample/fixtures/sample_salary_bands.xlsx")

    def test_parse_xlsx_sheets_and_tables(self):
        """Parses XLSX workbook worksheets into sections and tabular text."""
        parsed = self.parser.parse(self.xlsx_path)

        self.assertEqual(parsed.metadata.doc_id, "POL-SB-003")
        self.assertEqual(parsed.metadata.version, "3.0")
        self.assertEqual(parsed.metadata.effective_date, "2025-01-01")

        # Two worksheets: Salary Bands, Allowances Schedule
        self.assertEqual(len(parsed.sections), 2)
        headings = [s.section_heading for s in parsed.sections]
        self.assertIn("Salary Bands", headings)
        self.assertIn("Allowances Schedule", headings)

        sec1 = parsed.sections[0]
        self.assertIn("Associate Analyst", sec1.section_content)
        self.assertIn("65000", sec1.section_content)


class TestPDFParserAndOCR(unittest.TestCase):
    """Test suite for PDF parser and pluggable OCR integration."""

    def setUp(self):
        self.fixtures_dir = Path("data/sample/fixtures")
        self.pdf_path = self.fixtures_dir / "sample_security_policy.pdf"
        self.scanned_pdf_path = self.fixtures_dir / "sample_scanned_policy.pdf"

    def test_parse_native_pdf(self):
        """Parses native PDF containing compressed text streams."""
        parser = PDFParser()
        parsed = parser.parse(self.pdf_path)

        self.assertEqual(parsed.metadata.doc_id, "POL-SEC-004")
        self.assertEqual(parsed.metadata.version, "2.2")
        self.assertEqual(parsed.metadata.effective_date, "2025-04-01")
        self.assertIn("Information Security Policy", parsed.metadata.document_title)

        self.assertGreaterEqual(len(parsed.sections), 2)
        headings = [s.section_heading for s in parsed.sections]
        self.assertTrue(any("Password Complexity" in h for h in headings))
        self.assertTrue(any("Security Incident" in h for h in headings))

    def test_scanned_pdf_triggers_pluggable_ocr(self):
        """Scanned PDF with low text density invokes pluggable OCR engine."""
        mock_ocr = MockOCREngine(
            default_text=(
                "Scanned Archival Policy\n"
                "Doc ID: POL-SCAN-099\n"
                "Version: 1.0\n"
                "Effective Date: 2025-05-01\n\n"
                "1. Document Retention Schedule\n"
                "All financial transaction logs must be retained for 7 years in secure cold storage.\n\n"
                "2. Physical Security Access\n"
                "Data centers require biometric authentication and dual-custody authorization."
            )
        )
        parser = PDFParser(ocr_engine=mock_ocr)
        parsed = parser.parse(self.scanned_pdf_path)

        self.assertGreater(mock_ocr.invocation_count, 0)
        self.assertEqual(parsed.metadata.doc_id, "POL-SCAN-099")
        headings = [s.section_heading for s in parsed.sections]
        self.assertTrue(any("Retention" in h for h in headings))
        self.assertTrue(any("Physical Security" in h for h in headings))

    def test_is_scanned_pdf_utility(self):
        """Verifies text density detection for scanned documents."""
        self.assertTrue(is_scanned_pdf("", page_count=1))
        self.assertTrue(is_scanned_pdf("   \n  ", page_count=1))
        self.assertTrue(is_scanned_pdf("Short header", page_count=2, min_chars_per_page=40))
        self.assertFalse(is_scanned_pdf("A" * 200, page_count=1, min_chars_per_page=40))


class TestDocumentNormalizer(unittest.TestCase):
    """Test suite for converting ParsedDocument into PolicyRetrieverPipeline format."""

    def test_normalizer_schema_adherence(self):
        """Ensures generated section dictionaries match the exact retrieval pipeline schema."""
        meta = DocumentMetadata(
            doc_id="POL-TEST-001",
            document_title="Test Normalizer Policy",
            version="1.1",
            effective_date="2025-06-01",
        )
        sections = [
            DocumentSection(
                section_heading="Test Heading A",
                section_content="Paragraph 1.   Multiple   spaces.\n\n\nParagraph 2.",
                section_index=0,
            ),
            DocumentSection(
                section_heading="Test Heading B",
                section_content="Content for section B.",
                section_index=1,
            ),
        ]
        parsed = ParsedDocument(metadata=meta, sections=sections, raw_text="raw text")

        policy_sections = convert_to_policy_sections(parsed)

        self.assertEqual(len(policy_sections), 2)
        required_keys = {"doc_id", "document_title", "section_heading", "section_content", "version", "effective_date"}

        for item in policy_sections:
            self.assertTrue(required_keys.issubset(item.keys()))
            self.assertEqual(item["doc_id"], "POL-TEST-001")
            self.assertEqual(item["document_title"], "Test Normalizer Policy")

        # Verify whitespace normalization
        self.assertNotIn("   ", policy_sections[0]["section_content"])
        self.assertNotIn("\n\n\n", policy_sections[0]["section_content"])

    def test_normalizer_empty_document_raises_value_error(self):
        """ParsedDocument with no sections and no raw text raises ValueError."""
        parsed = ParsedDocument(metadata=DocumentMetadata(), sections=[], raw_text="")
        with self.assertRaises(ValueError):
            convert_to_policy_sections(parsed)


class TestDocumentIngestionPipeline(unittest.TestCase):
    """Test suite for DocumentIngestionPipeline and retrieval pipeline integration."""

    def setUp(self):
        self.fixtures_dir = Path("data/sample/fixtures")
        self.pipeline = DocumentIngestionPipeline()

    def test_ingest_all_individual_formats(self):
        """Pipeline ingests HTML, DOCX, XLSX, and PDF files."""
        formats = [
            ("sample_remote_work_policy.html", "POL-RW-001"),
            ("sample_expense_policy.docx", "POL-TE-002"),
            ("sample_salary_bands.xlsx", "POL-SB-003"),
            ("sample_security_policy.pdf", "POL-SEC-004"),
        ]

        for filename, expected_id in formats:
            path = self.fixtures_dir / filename
            sections = self.pipeline.ingest_file(path)

            self.assertGreater(len(sections), 0)
            self.assertEqual(sections[0]["doc_id"], expected_id)
            self.assertIn("section_content", sections[0])
            self.assertIn("section_heading", sections[0])

    def test_ingest_directory(self):
        """Pipeline ingests all documents in a directory."""
        all_sections = self.pipeline.ingest_directory(self.fixtures_dir)
        self.assertGreaterEqual(len(all_sections), 10)

        doc_ids = {s["doc_id"] for s in all_sections}
        self.assertIn("POL-RW-001", doc_ids)
        self.assertIn("POL-TE-002", doc_ids)
        self.assertIn("POL-SB-003", doc_ids)
        self.assertIn("POL-SEC-004", doc_ids)

    def test_direct_handoff_to_retrieval_pipeline(self):
        """End-to-End Test: Output of DocumentIngestionPipeline is passed directly to PolicyRetrieverPipeline.build_index()."""
        # 1. Ingest synthetic policy documents
        docx_file = self.fixtures_dir / "sample_expense_policy.docx"
        ingested_sections = self.pipeline.ingest_file(docx_file)

        self.assertGreater(len(ingested_sections), 0)

        # 2. Build index directly in PolicyRetrieverPipeline
        mock_embedding = MockEmbeddingModel(dimension=16)
        retriever = PolicyRetrieverPipeline(
            embedding_model=mock_embedding,
            chunk_strategy="section_aware",
            chunk_size=300,
            chunk_overlap=50,
            rrf_k=60,
        )

        num_indexed = retriever.build_index(ingested_sections)
        self.assertGreater(num_indexed, 0)
        self.assertTrue(retriever.is_indexed)

        # 3. Search synthetic query
        results = retriever.search("Dinner daily limit", top_k=3)
        self.assertGreater(len(results), 0)

        # Confirm that retrieved results contain the expected dinner allowance table
        all_retrieved_text = " ".join(r["chunk_text"] for r in results)
        self.assertEqual(results[0]["doc_id"], "POL-TE-002")
        self.assertIn("Expense", results[0]["document_title"])
        self.assertIn("Dinner", all_retrieved_text)
        self.assertIn("$50.00", all_retrieved_text)


if __name__ == "__main__":
    unittest.main()
