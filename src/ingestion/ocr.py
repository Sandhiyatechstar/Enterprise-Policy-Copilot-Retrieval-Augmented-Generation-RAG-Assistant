"""
Pluggable Local OCR Component for Enterprise Policy Copilot.

Provides an extensible, local-only interface for optical character recognition
over scanned PDF documents and embedded page images.

Security Compliance:
- Strictly local CPU execution.
- No cloud APIs, no external network calls.
- Deterministic mock provided for testing and offline environments.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Union


class BaseOCREngine(ABC):
    """Abstract base class for pluggable local OCR engines."""

    @abstractmethod
    def extract_text(self, image_data: Union[bytes, Any], **kwargs: Any) -> str:
        """Extract text from an image or raw page image bytes.

        Args:
            image_data: Raw image bytes or PIL Image object.
            **kwargs: Engine-specific parameters (e.g. lang, psm).

        Returns:
            Extracted text string.
        """
        pass

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """Return the descriptive name of the OCR engine."""
        pass


class MockOCREngine(BaseOCREngine):
    """Deterministic local mock OCR engine for testing and offline environments."""

    def __init__(
        self,
        default_text: str = "Scanned Policy Document [Mock OCR Text]",
        text_mapping: Optional[Dict[str, str]] = None,
        custom_handler: Optional[Callable[[Union[bytes, Any]], str]] = None,
    ) -> None:
        """Initialize MockOCREngine.

        Args:
            default_text: Fallback text to return if no specific mapping matches.
            text_mapping: Optional dict mapping byte signatures/hashes or keywords to text.
            custom_handler: Optional custom callback function taking image_data and returning str.
        """
        self.default_text = default_text
        self.text_mapping = text_mapping or {}
        self.custom_handler = custom_handler
        self.invocation_count = 0

    @property
    def engine_name(self) -> str:
        return "MockOCREngine"

    def extract_text(self, image_data: Union[bytes, Any], **kwargs: Any) -> str:
        """Return deterministic mock text without external calls."""
        self.invocation_count += 1
        if self.custom_handler is not None:
            return self.custom_handler(image_data)

        if isinstance(image_data, bytes):
            for pattern, text in self.text_mapping.items():
                if pattern.encode("utf-8") in image_data:
                    return text

        return self.default_text


class TesseractOCREngine(BaseOCREngine):
    """Local Tesseract OCR engine wrapper (pluggable when tesseract is installed)."""

    def __init__(self, tesseract_cmd: Optional[str] = None, lang: str = "eng") -> None:
        """Initialize TesseractOCREngine.

        Args:
            tesseract_cmd: Optional path to local tesseract executable.
            lang: OCR language code (default 'eng').

        Raises:
            ImportError: If pytesseract is not installed.
        """
        try:
            import pytesseract  # type: ignore
            self._pytesseract = pytesseract
            if tesseract_cmd:
                self._pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        except ImportError:
            raise ImportError(
                "pytesseract is not installed in the environment. "
                "Install pytesseract and tesseract-ocr locally to use TesseractOCREngine, "
                "or use MockOCREngine for testing."
            )
        self.lang = lang

    @property
    def engine_name(self) -> str:
        return "TesseractOCREngine"

    def extract_text(self, image_data: Union[bytes, Any], **kwargs: Any) -> str:
        """Extract text from an image using local Tesseract."""
        from io import BytesIO
        from PIL import Image  # type: ignore

        if isinstance(image_data, bytes):
            image = Image.open(BytesIO(image_data))
        else:
            image = image_data

        lang = kwargs.get("lang", self.lang)
        text: str = self._pytesseract.image_to_string(image, lang=lang)
        return text.strip()


def is_scanned_pdf(extracted_text: str, page_count: int = 1, min_chars_per_page: int = 40) -> bool:
    """Determine whether a PDF appears to be a scanned document based on text density.

    Args:
        extracted_text: Text extracted from native PDF streams.
        page_count: Number of pages in the PDF.
        min_chars_per_page: Minimum character threshold per page to consider native text.

    Returns:
        True if the PDF appears scanned (low or zero text density), False otherwise.
    """
    cleaned = extracted_text.strip()
    if not cleaned:
        return True
    total_threshold = max(min_chars_per_page * max(1, page_count), 20)
    return len(cleaned) < total_threshold
