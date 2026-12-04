"""
Core data models and base parser interfaces for Document Ingestion.

Enterprise Policy Copilot - Document Ingestion Module
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


@dataclass
class DocumentMetadata:
    """Metadata attributes extracted from or associated with a document."""

    doc_id: str = ""
    document_title: str = ""
    version: str = "1.0"
    effective_date: str = ""
    author: str = ""
    file_type: str = ""
    source_path: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary format."""
        return {
            "doc_id": self.doc_id,
            "document_title": self.document_title,
            "version": self.version,
            "effective_date": self.effective_date,
            "author": self.author,
            "file_type": self.file_type,
            "source_path": self.source_path,
            **self.extra,
        }


@dataclass
class DocumentSection:
    """A semantic section extracted from an ingested policy document."""

    section_heading: str
    section_content: str
    section_index: int = 0
    section_level: int = 1
    tables: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert section to dictionary format."""
        return {
            "section_heading": self.section_heading,
            "section_content": self.section_content,
            "section_index": self.section_index,
            "section_level": self.section_level,
            "tables": self.tables,
            **self.metadata,
        }


@dataclass
class ParsedDocument:
    """Intermediate representation of a parsed policy document."""

    metadata: DocumentMetadata
    sections: List[DocumentSection] = field(default_factory=list)
    raw_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize parsed document to structured dictionary."""
        return {
            "metadata": self.metadata.to_dict(),
            "sections": [s.to_dict() for s in self.sections],
            "raw_text_length": len(self.raw_text),
        }


class BaseParser(ABC):
    """Abstract base class for all file type parsers."""

    @abstractmethod
    def parse(self, file_path: Union[str, Path], **kwargs: Any) -> ParsedDocument:
        """Parse an input document into a structured ParsedDocument.

        Args:
            file_path: Path to the target document.
            **kwargs: Parser-specific options.

        Returns:
            ParsedDocument containing metadata and semantic sections.

        Raises:
            FileNotFoundError: If file_path does not exist.
            ValueError: If file content cannot be parsed.
        """
        pass


def detect_file_type(file_path: Union[str, Path]) -> str:
    """Detect file format using magic bytes where possible, falling back to extension.

    Supported formats: 'pdf', 'docx', 'html', 'xlsx'.

    Args:
        file_path: Path to the target file.

    Returns:
        Canonical file type string ('pdf', 'docx', 'html', 'xlsx').

    Raises:
        FileNotFoundError: If file does not exist.
        ValueError: If file format is unrecognized or unsupported.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = path.suffix.lower().lstrip(".")

    # Read first 16 bytes for magic signature detection
    try:
        with open(path, "rb") as f:
            header = f.read(16)
    except Exception as e:
        raise ValueError(f"Could not read file header for {file_path}: {e}")

    # PDF signature: %PDF-
    if header.startswith(b"%PDF-"):
        return "pdf"

    # ZIP-based OpenXML formats: PK\x03\x04
    if header.startswith(b"PK\x03\x04"):
        if ext in ("docx", "docm"):
            return "docx"
        if ext in ("xlsx", "xlsm", "xlsb"):
            return "xlsx"
        # Deep inspect zip structure if extension is ambiguous or missing
        try:
            import zipfile
            with zipfile.ZipFile(path, "r") as zf:
                names = zf.namelist()
                if any(n.startswith("word/") for n in names):
                    return "docx"
                if any(n.startswith("xl/") for n in names):
                    return "xlsx"
        except Exception:
            pass

    # HTML detection: check extension or common HTML tags in header
    if ext in ("html", "htm", "xhtml"):
        return "html"

    # Check for text HTML tags in first 512 bytes
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            sample = f.read(512).lower()
            if "<!doctype html" in sample or "<html" in sample or "<head" in sample or "<body" in sample:
                return "html"
    except Exception:
        pass

    # Fallback to extensions if magic bytes inconclusive
    if ext in ("pdf",):
        return "pdf"
    if ext in ("docx",):
        return "docx"
    if ext in ("xlsx",):
        return "xlsx"

    raise ValueError(
        f"Unsupported or unrecognized file format: '{path.name}' (extension: '{ext}'). "
        "Supported formats: pdf, docx, html, xlsx."
    )
