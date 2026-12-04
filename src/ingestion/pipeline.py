"""
Document Ingestion Pipeline Facade for Enterprise Policy Copilot.

Provides a unified ingestion interface that:
1. Detects document format (PDF, DOCX, HTML, XLSX).
2. Routes to the appropriate parser.
3. Invokes pluggable OCR if scanned documents are encountered.
4. Normalizes extracted documents into policy sections directly consumed by PolicyRetrieverPipeline.build_index().
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from src.ingestion.base import (
    BaseParser,
    DocumentMetadata,
    DocumentSection,
    ParsedDocument,
    detect_file_type,
)
from src.ingestion.document_register import DocumentRecord, DocumentRegister
from src.ingestion.docx_parser import DOCXParser
from src.ingestion.html_parser import HTMLParser
from src.ingestion.normalizer import convert_to_policy_sections
from src.ingestion.ocr import BaseOCREngine, MockOCREngine
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.version_manager import PolicyVersionManager
from src.ingestion.xlsx_parser import XLSXParser


class DocumentIngestionPipeline:
    """Unified document ingestion pipeline coordinator."""

    def __init__(
        self,
        ocr_engine: Optional[BaseOCREngine] = None,
        custom_parsers: Optional[Dict[str, BaseParser]] = None,
        register: Optional[DocumentRegister] = None,
        as_of_date: Optional[Union[str, Any]] = None,
    ) -> None:
        """Initialize DocumentIngestionPipeline.

        Args:
            ocr_engine: Pluggable OCR engine for scanned PDF documents.
                        If None, MockOCREngine is used as offline fallback.
            custom_parsers: Optional dictionary of custom parser overrides keyed by file type.
            register: Optional DocumentRegister instance containing official catalog metadata.
            as_of_date: Optional evaluation date string ('YYYY-MM-DD') or date object.
        """
        self.ocr_engine = ocr_engine or MockOCREngine()
        self.register = register or DocumentRegister()
        self.as_of_date = as_of_date

        # Default parser registry
        self.parsers: Dict[str, BaseParser] = {
            "pdf": PDFParser(ocr_engine=self.ocr_engine),
            "docx": DOCXParser(),
            "html": HTMLParser(),
            "xlsx": XLSXParser(),
        }

        # Apply any custom parser overrides
        if custom_parsers:
            self.parsers.update(custom_parsers)

        self.last_version_manager: Optional[PolicyVersionManager] = None

    def parse_document(self, file_path: Union[str, Path], **kwargs: Any) -> ParsedDocument:
        """Parse a document and return the intermediate ParsedDocument representation.

        Args:
            file_path: Path to target file.
            **kwargs: Extra parser-specific keyword arguments.

        Returns:
            ParsedDocument containing metadata, sections, and tables.

        Raises:
            FileNotFoundError: If the file is not found.
            ValueError: If file format is unsupported or parsing fails.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_type = detect_file_type(path)
        parser = self.parsers.get(file_type)

        if parser is None:
            raise ValueError(f"No registered parser available for detected file type: '{file_type}'")

        return parser.parse(path, **kwargs)

    def ingest_file(
        self,
        file_path: Union[str, Path],
        override_doc_id: str = "",
        override_title: str = "",
        override_version: str = "",
        override_effective_date: str = "",
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Ingest a single document and return normalized policy sections ready for retrieval.

        Args:
            file_path: Path to target file.
            override_doc_id: Optional doc_id override.
            override_title: Optional title override.
            override_version: Optional version override.
            override_effective_date: Optional effective date override.
            **kwargs: Parser arguments.

        Returns:
            List of structured policy section dictionaries:
            [{
                'doc_id': str,
                'document_title': str,
                'section_heading': str,
                'section_content': str,
                'version': str,
                'effective_date': str
            }, ...]
        """
        parsed_doc = self.parse_document(file_path, **kwargs)
        return convert_to_policy_sections(
            parsed_doc=parsed_doc,
            override_doc_id=override_doc_id,
            override_title=override_title,
            override_version=override_version,
            override_effective_date=override_effective_date,
        )

    def ingest_directory(
        self,
        directory_path: Union[str, Path],
        recursive: bool = True,
        supported_types: Optional[Sequence[str]] = None,
        filter_active_versions: bool = False,
        register: Optional[DocumentRegister] = None,
        as_of_date: Optional[Union[str, Any]] = None,
        include_superseded: bool = False,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Ingest all supported documents in a directory.

        Args:
            directory_path: Path to the directory.
            recursive: Whether to scan subdirectories recursively.
            supported_types: Allowed formats (e.g. ('pdf', 'docx', 'html', 'xlsx')).
                             If None, defaults to all supported types.
            filter_active_versions: If True, applies PolicyVersionManager to deduplicate
                                    and filter out superseded/inactive/future policies.
            register: Optional DocumentRegister to use when filtering active versions.
            as_of_date: Date to evaluate active versions ('YYYY-MM-DD').
            include_superseded: If True with filter_active_versions, includes superseded
                                policies with provenance annotations.
            **kwargs: Extra parser arguments.

        Returns:
            Aggregated list of extracted policy section dictionaries.
        """
        dir_p = Path(directory_path)
        if not dir_p.is_dir():
            raise NotADirectoryError(f"Directory not found: {directory_path}")

        allowed = set(supported_types) if supported_types else set(self.parsers.keys())

        files = dir_p.rglob("*") if recursive else dir_p.glob("*")
        candidate_files = []
        for f in sorted(files):
            if not f.is_file():
                continue
            ext = f.suffix.lower().lstrip(".")
            if ext in ("pdf", "docx", "html", "htm", "xlsx"):
                try:
                    detected_type = detect_file_type(f)
                    if detected_type in allowed:
                        candidate_files.append(f)
                except Exception:
                    continue

        if filter_active_versions:
            return self.ingest_with_version_management(
                files=candidate_files,
                register=register or self.register,
                as_of_date=as_of_date or self.as_of_date,
                include_superseded=include_superseded,
                **kwargs,
            )

        all_sections: List[Dict[str, Any]] = []
        for f in candidate_files:
            try:
                sections = self.ingest_file(f, **kwargs)
                all_sections.extend(sections)
            except Exception:
                continue

        return all_sections

    def ingest_with_version_management(
        self,
        files: Sequence[Union[str, Path]],
        register: Optional[DocumentRegister] = None,
        as_of_date: Optional[Union[str, Any]] = None,
        include_superseded: bool = False,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Ingest files with content hash deduplication and policy version management.

        Ensures:
        1. Duplicate files (matching SHA-256 hash) are excluded.
        2. Extracted metadata is matched against the DocumentRegister.
        3. Multiple versions of each policy (doc_id) are evaluated.
        4. Only the latest effective active version as of as_of_date is indexed.
        5. Future-effective and superseded/inactive versions are safely omitted.
        6. Provenance (owner, effective_from, content_hash, status) is attached.

        Args:
            files: List of file paths to ingest.
            register: DocumentRegister instance or None to use pipeline default.
            as_of_date: Evaluation date ('YYYY-MM-DD'). Defaults to pipeline as_of_date or today.
            include_superseded: Whether to include superseded policies with is_active_version=False.
            **kwargs: Extra parser arguments.

        Returns:
            List of indexable policy section dictionaries matching the retrieval pipeline contract.
        """
        active_register = register or self.register
        eval_date = as_of_date or self.as_of_date
        vm = PolicyVersionManager(register=active_register, as_of_date=eval_date)
        self.last_version_manager = vm

        for f_path in files:
            path = Path(f_path)
            if not path.is_file():
                continue
            try:
                sections = self.ingest_file(path, **kwargs)
                vm.track_document(path, sections)
            except Exception:
                continue

        return vm.get_indexable_policy_sections(include_superseded=include_superseded)
