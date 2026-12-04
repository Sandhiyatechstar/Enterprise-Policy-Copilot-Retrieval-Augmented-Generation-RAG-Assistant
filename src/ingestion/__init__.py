"""Document Ingestion and OCR Module for Enterprise Policy Copilot."""

from src.ingestion.base import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    ParsedDocument,
    detect_file_type,
)
from src.ingestion.document_register import (
    DocumentRecord,
    DocumentRegister,
)
from src.ingestion.docx_parser import DOCXParser
from src.ingestion.html_parser import HTMLParser
from src.ingestion.normalizer import convert_to_policy_sections
from src.ingestion.ocr import (
    BaseOCREngine,
    MockOCREngine,
    TesseractOCREngine,
    is_scanned_pdf,
)
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.pipeline import DocumentIngestionPipeline
from src.ingestion.version_manager import (
    PolicyVersionManager,
    compute_content_hash,
    compute_file_hash,
    parse_date,
    parse_version,
)
from src.ingestion.xlsx_parser import XLSXParser

__all__ = [
    # Core Base Models
    "DocumentMetadata",
    "DocumentSection",
    "ParsedDocument",
    "BaseParser",
    "detect_file_type",
    # Document Register & Metadata Catalog
    "DocumentRecord",
    "DocumentRegister",
    # Version Management & Deduplication
    "PolicyVersionManager",
    "compute_file_hash",
    "compute_content_hash",
    "parse_version",
    "parse_date",
    # Parsers
    "PDFParser",
    "DOCXParser",
    "HTMLParser",
    "XLSXParser",
    # OCR Components
    "BaseOCREngine",
    "MockOCREngine",
    "TesseractOCREngine",
    "is_scanned_pdf",
    # Normalizer & Pipeline Facade
    "convert_to_policy_sections",
    "DocumentIngestionPipeline",
]
