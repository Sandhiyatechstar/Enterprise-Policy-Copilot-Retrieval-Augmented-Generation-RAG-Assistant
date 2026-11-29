"""
Unit and Integration Tests for Policy Version Management, Document Register,
and Content Hash Deduplication (src/ingestion/version_manager.py, document_register.py).

Tests:
1. DocumentRegister loading from JSON/CSV and field validation.
2. Cryptographic content hashing (SHA-256) and exact file deduplication.
3. Version string parsing (parse_version) and date parsing (parse_date).
4. Policy version resolution: selecting latest effective active version.
5. Future-effective policy handling (rejecting policies with effective_from > as_of_date).
6. Inactive/archived policy exclusion (status != 'active').
7. Missing register metadata fallback handling.
8. Preservation of document provenance (owner, content_hash, source_file).
9. Exclusion of superseded, future, and duplicate sections from retrieval indexing.
10. End-to-end integration test with PolicyRetrieverPipeline confirming that
    superseded policy rules are never retrieved in search results.
"""

from __future__ import annotations

import datetime
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.ingestion.document_register import DocumentRecord, DocumentRegister
from src.ingestion.pipeline import DocumentIngestionPipeline
from src.ingestion.version_manager import (
    PolicyVersionManager,
    compute_content_hash,
    compute_file_hash,
    parse_date,
    parse_version,
)
from src.retrieval.pipeline import PolicyRetrieverPipeline


class MockEmbeddingModel:
    """Fast deterministic mock embedding model for retrieval verification."""

    def __init__(self, dimension: int = 16):
        self.dim = dimension

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, sentences, **kwargs):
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


class TestDocumentRegister(unittest.TestCase):
    """Test suite for DocumentRegister and DocumentRecord."""

    def setUp(self):
        self.register_json_path = Path("data/sample/synthetic_document_register.json")

    def test_load_register_from_json(self):
        """Loads and indexes records from synthetic JSON register."""
        reg = DocumentRegister.load_json(self.register_json_path)
        self.assertGreaterEqual(len(reg), 6)

        rec = reg.get_by_file_name("annual_leave_v2.0.html")
        self.assertIsNotNone(rec)
        self.assertEqual(rec.doc_id, "POL-AL-001")
        self.assertEqual(rec.owner, "HR Operations")
        self.assertEqual(rec.version, "2.0")
        self.assertEqual(rec.status, "active")

    def test_lookup_by_doc_id_returns_multiple_versions(self):
        """Register retrieves all versions mapped to a given doc_id."""
        reg = DocumentRegister.load_json(self.register_json_path)
        versions = reg.get_by_doc_id("POL-AL-001")
        self.assertGreaterEqual(len(versions), 3)
        ver_numbers = [v.version for v in versions]
        self.assertIn("1.0", ver_numbers)
        self.assertIn("2.0", ver_numbers)
        self.assertIn("3.0", ver_numbers)

    def test_missing_required_fields_raises_value_error(self):
        """DocumentRecord rejects empty doc_id or file_name."""
        with self.assertRaises(ValueError):
            DocumentRecord(
                doc_id="",
                title="Title",
                owner="HR",
                version="1.0",
                effective_from="2025-01-01",
                status="active",
                file_name="test.html",
            )

        with self.assertRaises(ValueError):
            DocumentRecord(
                doc_id="POL-001",
                title="Title",
                owner="HR",
                version="1.0",
                effective_from="2025-01-01",
                status="active",
                file_name="",
            )


class TestContentHashingAndDeduplication(unittest.TestCase):
    """Test suite for content hashing and duplicate detection."""

    def setUp(self):
        self.versions_dir = Path("data/sample/fixtures/versions")

    def test_compute_file_hash_determinism(self):
        """File hash produces deterministic 64-character SHA-256 string."""
        f_path = self.versions_dir / "annual_leave_v2.0.html"
        hash1 = compute_file_hash(f_path)
        hash2 = compute_file_hash(f_path)
        self.assertEqual(hash1, hash2)
        self.assertEqual(len(hash1), 64)

    def test_duplicate_file_detection(self):
        """Identical files with different names are recognized as duplicates."""
        f_orig = self.versions_dir / "annual_leave_v2.0.html"
        f_copy = self.versions_dir / "annual_leave_v2.0_copy.html"

        self.assertEqual(compute_file_hash(f_orig), compute_file_hash(f_copy))

        vm = PolicyVersionManager()
        t1 = vm.track_document(f_orig, [{"doc_id": "POL-AL-001", "section_heading": "Test", "section_content": "A"}])
        t2 = vm.track_document(f_copy, [{"doc_id": "POL-AL-001", "section_heading": "Test", "section_content": "A"}])

        self.assertFalse(t1.is_duplicate)
        self.assertTrue(t2.is_duplicate)
        self.assertEqual(t2.duplicate_of, str(f_orig))


class TestVersionAndDateParsing(unittest.TestCase):
    """Test suite for version and date parsing utility functions."""

    def test_parse_version(self):
        """Parses version strings into comparable integer tuples."""
        self.assertEqual(parse_version("1.0"), (1, 0))
        self.assertEqual(parse_version("v2.1.4"), (2, 1, 4))
        self.assertEqual(parse_version("3"), (3,))
        self.assertGreater(parse_version("2.1"), parse_version("2.0"))
        self.assertGreater(parse_version("2.0.1"), parse_version("2.0"))
        self.assertEqual(parse_version("invalid"), (0,))

    def test_parse_date(self):
        """Parses ISO dates into datetime.date objects."""
        self.assertEqual(parse_date("2025-01-15"), datetime.date(2025, 1, 15))
        self.assertEqual(parse_date("2024/06/01"), datetime.date(2024, 6, 1))
        self.assertIsNone(parse_date(""))
        self.assertIsNone(parse_date("not-a-date"))


class TestPolicyVersionSelection(unittest.TestCase):
    """Test suite for active version resolution rules."""

    def setUp(self):
        self.versions_dir = Path("data/sample/fixtures/versions")
        self.register = DocumentRegister.load_json(Path("data/sample/synthetic_document_register.json"))
        # Standard evaluation date: 2025-06-01
        self.as_of_date = datetime.date(2025, 6, 1)

    def test_select_latest_effective_active_version(self):
        """Given v1.0 (2023) and v2.0 (2024), selects v2.0 as current active."""
        vm = PolicyVersionManager(register=self.register, as_of_date=self.as_of_date)

        f_v1 = self.versions_dir / "annual_leave_v1.0.html"
        f_v2 = self.versions_dir / "annual_leave_v2.0.html"

        vm.track_document(f_v1, [{"doc_id": "POL-AL-001", "section_heading": "Entitlement", "section_content": "20 days"}])
        vm.track_document(f_v2, [{"doc_id": "POL-AL-001", "section_heading": "Entitlement", "section_content": "25 days"}])

        active_map = vm.resolve_active_versions()
        self.assertIn("POL-AL-001", active_map)

        selected = active_map["POL-AL-001"]
        self.assertEqual(selected.version, "2.0")
        self.assertTrue(selected.is_active_version)

        # Check that v1.0 was marked superseded
        v1_doc = next(d for d in vm._tracked_docs if d.version == "1.0")
        self.assertFalse(v1_doc.is_active_version)
        self.assertIn("Superseded", v1_doc.resolution_note)

    def test_future_effective_version_rejected(self):
        """Future policy (v3.0, 2027) is NOT selected as current when as_of_date is in 2025."""
        vm = PolicyVersionManager(register=self.register, as_of_date=self.as_of_date)

        f_v1 = self.versions_dir / "annual_leave_v1.0.html"
        f_v2 = self.versions_dir / "annual_leave_v2.0.html"
        f_v3 = self.versions_dir / "annual_leave_v3.0.html"

        vm.track_document(f_v1, [{"doc_id": "POL-AL-001", "section_heading": "Entitlement", "section_content": "20 days"}])
        vm.track_document(f_v2, [{"doc_id": "POL-AL-001", "section_heading": "Entitlement", "section_content": "25 days"}])
        vm.track_document(f_v3, [{"doc_id": "POL-AL-001", "section_heading": "Entitlement", "section_content": "30 days"}])

        active_map = vm.resolve_active_versions()
        selected = active_map["POL-AL-001"]

        # Crucial Rule: v2.0 remains current; v3.0 is rejected because 2027-01-01 > 2025-06-01
        self.assertEqual(selected.version, "2.0")

        v3_doc = next(d for d in vm._tracked_docs if d.version == "3.0")
        self.assertFalse(v3_doc.is_active_version)
        self.assertIn("Future effective", v3_doc.resolution_note)

    def test_future_effective_becomes_active_when_as_of_date_advances(self):
        """When as_of_date is advanced into 2027, v3.0 becomes eligible and is selected."""
        future_date = datetime.date(2027, 2, 1)
        vm = PolicyVersionManager(register=self.register, as_of_date=future_date)

        f_v2 = self.versions_dir / "annual_leave_v2.0.html"
        f_v3 = self.versions_dir / "annual_leave_v3.0.html"

        vm.track_document(f_v2, [{"doc_id": "POL-AL-001", "section_heading": "Entitlement", "section_content": "25 days"}])
        vm.track_document(f_v3, [{"doc_id": "POL-AL-001", "section_heading": "Entitlement", "section_content": "30 days"}])

        active_map = vm.resolve_active_versions()
        self.assertEqual(active_map["POL-AL-001"].version, "3.0")

    def test_inactive_policy_excluded(self):
        """Documents marked status='inactive' or 'archived' are never selected."""
        vm = PolicyVersionManager(register=self.register, as_of_date=self.as_of_date)

        f_old = self.versions_dir / "legacy_travel_policy.docx"
        vm.track_document(f_old, [{"doc_id": "POL-OLD-999", "section_heading": "Old Rule", "section_content": "Old"}])

        active_map = vm.resolve_active_versions()
        self.assertNotIn("POL-OLD-999", active_map)

    def test_missing_metadata_fallback(self):
        """Files not present in the register use extracted metadata safely."""
        vm = PolicyVersionManager(register=DocumentRegister(), as_of_date=self.as_of_date)

        f_v2 = self.versions_dir / "annual_leave_v2.0.html"
        tracked = vm.track_document(
            f_v2,
            sections=[{
                "doc_id": "POL-UNREGISTERED-001",
                "document_title": "Unregistered Policy",
                "section_heading": "Intro",
                "section_content": "Some policy content.",
                "version": "1.0",
                "effective_date": "2024-01-01",
            }]
        )

        self.assertEqual(tracked.doc_id, "POL-UNREGISTERED-001")
        self.assertEqual(tracked.title, "Unregistered Policy")

        active_map = vm.resolve_active_versions()
        self.assertIn("POL-UNREGISTERED-001", active_map)


class TestRetrievalExclusionAndProvenance(unittest.TestCase):
    """Test suite for retrieval section filtering and provenance preservation."""

    def setUp(self):
        self.versions_dir = Path("data/sample/fixtures/versions")
        self.register = DocumentRegister.load_json(Path("data/sample/synthetic_document_register.json"))
        self.as_of_date = datetime.date(2025, 6, 1)

    def test_indexable_sections_exclude_superseded_and_duplicates(self):
        """Only current active sections are returned when include_superseded=False."""
        vm = PolicyVersionManager(register=self.register, as_of_date=self.as_of_date)

        # Track v1.0, v2.0, v3.0, and duplicate v2.0_copy
        vm.track_document(self.versions_dir / "annual_leave_v1.0.html", [{"section_heading": "Entitlement", "section_content": "20 days"}])
        vm.track_document(self.versions_dir / "annual_leave_v2.0.html", [{"section_heading": "Entitlement", "section_content": "25 days"}])
        vm.track_document(self.versions_dir / "annual_leave_v3.0.html", [{"section_heading": "Entitlement", "section_content": "30 days"}])
        vm.track_document(self.versions_dir / "annual_leave_v2.0_copy.html", [{"section_heading": "Entitlement", "section_content": "25 days"}])

        indexable = vm.get_indexable_policy_sections(include_superseded=False)

        # Must contain EXACTLY 1 section corresponding to v2.0
        self.assertEqual(len(indexable), 1)
        sec = indexable[0]
        self.assertEqual(sec["version"], "2.0")
        self.assertEqual(sec["section_content"], "25 days")
        self.assertTrue(sec["is_active_version"])

        # Provenance keys verified
        self.assertIn("owner", sec)
        self.assertEqual(sec["owner"], "HR Operations")
        self.assertIn("content_hash", sec)
        self.assertIn("source_file", sec)
        self.assertEqual(sec["source_file"], "annual_leave_v2.0.html")

    def test_summary_diagnostics(self):
        """Summary reports correct counts for duplicates, active, superseded, and future."""
        vm = PolicyVersionManager(register=self.register, as_of_date=self.as_of_date)
        vm.track_document(self.versions_dir / "annual_leave_v1.0.html", [{"section_heading": "E", "section_content": "1"}])
        vm.track_document(self.versions_dir / "annual_leave_v2.0.html", [{"section_heading": "E", "section_content": "2"}])
        vm.track_document(self.versions_dir / "annual_leave_v3.0.html", [{"section_heading": "E", "section_content": "3"}])
        vm.track_document(self.versions_dir / "annual_leave_v2.0_copy.html", [{"section_heading": "E", "section_content": "2"}])

        summary = vm.get_summary()
        self.assertEqual(summary["total_documents_scanned"], 4)
        self.assertEqual(summary["duplicate_files_detected"], 1)
        self.assertEqual(summary["active_current_versions"], 1)
        self.assertEqual(summary["superseded_versions_excluded"], 1)
        self.assertEqual(summary["future_effective_excluded"], 1)


class TestPipelineVersionIntegration(unittest.TestCase):
    """End-to-end integration test connecting DocumentIngestionPipeline to PolicyRetrieverPipeline."""

    def test_superseded_rules_never_indexed_or_retrieved(self):
        """End-to-End Test:
        1. Ingest directory containing multiple versions (v1.0, v2.0, v3.0, and copy).
        2. Ingest with version management enabled.
        3. Index directly in PolicyRetrieverPipeline.
        4. Search 'annual leave entitlement'.
        5. Verify that ONLY v2.0 rule (25 days) is returned, and NEVER v1.0 (20 days) or v3.0 (30 days).
        """
        versions_dir = Path("data/sample/fixtures/versions")
        register = DocumentRegister.load_json(Path("data/sample/synthetic_document_register.json"))

        ingestion = DocumentIngestionPipeline(register=register, as_of_date="2025-06-01")

        # Ingest with version management enabled
        active_sections = ingestion.ingest_directory(
            directory_path=versions_dir,
            filter_active_versions=True,
        )

        # Verify only 1 active policy version returned for POL-AL-001
        self.assertEqual(len(active_sections), 1)
        self.assertEqual(active_sections[0]["version"], "2.0")
        self.assertIn("25 days", active_sections[0]["section_content"])

        # Feed into PolicyRetrieverPipeline
        mock_embedding = MockEmbeddingModel(dimension=16)
        retriever = PolicyRetrieverPipeline(
            embedding_model=mock_embedding,
            chunk_strategy="section_aware",
            chunk_size=300,
            chunk_overlap=50,
            rrf_k=60,
        )

        num_indexed = retriever.build_index(active_sections)
        self.assertGreater(num_indexed, 0)

        # Execute query
        results = retriever.search("annual leave entitlement", top_k=3)
        self.assertGreater(len(results), 0)

        top_chunk = results[0]["chunk_text"]
        self.assertIn("25 days", top_chunk)
        self.assertNotIn("20 days", top_chunk)
        self.assertNotIn("30 days", top_chunk)


if __name__ == "__main__":
    unittest.main()
