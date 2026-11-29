"""
Policy Version Management and Duplicate Detection for Enterprise Policy Copilot.

Responsibilities:
1. Content Hashing & Duplicate Detection: SHA-256 binary/text hashing to detect identical files.
2. Register Matching: Links parsed policy sections to official DocumentRegister records.
3. Policy Version Resolution: Identifies multiple versions of the same doc_id.
4. Active Version Selection:
   - Selects the latest effective active policy version as of a given date (as_of_date).
   - Rejects future-effective policies from being selected as current (effective_from > as_of_date).
   - Excludes inactive, archived, or superseded policy versions from the retrieval index.
5. Provenance Preservation: Retains owner, content hash, effective_from, status, and version metadata.
"""

from __future__ import annotations

import datetime
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from src.ingestion.document_register import DocumentRecord, DocumentRegister


def compute_file_hash(file_path: Union[str, Path], algorithm: str = "sha256") -> str:
    """Compute the cryptographic hash of a file's binary content.

    Args:
        file_path: Path to target file.
        algorithm: Hashing algorithm ('sha256', 'md5').

    Returns:
        Hexadecimal digest string.

    Raises:
        FileNotFoundError: If file does not exist.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for hashing: {file_path}")

    hasher = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_content_hash(text: str, algorithm: str = "sha256") -> str:
    """Compute cryptographic hash of a text string after whitespace normalization."""
    normalized = re.sub(r"\s+", " ", text.strip()).encode("utf-8")
    return hashlib.new(algorithm, normalized).hexdigest()


def parse_version(version_str: str) -> Tuple[int, ...]:
    """Parse a semantic/numeric version string into a comparable integer tuple.

    Examples:
        '2.1' -> (2, 1)
        'v1.0.3' -> (1, 0, 3)
        '3' -> (3,)
        '' -> (0,)
    """
    cleaned = re.sub(r"[^\d.]", "", str(version_str).strip())
    if not cleaned:
        return (0,)
    try:
        return tuple(int(part) for part in cleaned.split(".") if part)
    except ValueError:
        return (0,)


def parse_date(date_str: str) -> Optional[datetime.date]:
    """Parse ISO 8601 date string ('YYYY-MM-DD') into datetime.date object.

    Returns None if date_str is empty or unparseable.
    """
    cleaned = str(date_str).strip()
    if not cleaned:
        return None

    # Standard ISO format: YYYY-MM-DD
    match = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", cleaned)
    if match:
        try:
            return datetime.date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError:
            return None

    # Alternative format: YYYY/MM/DD
    match2 = re.search(r"\b(\d{4})/(\d{2})/(\d{2})\b", cleaned)
    if match2:
        try:
            return datetime.date(int(match2.group(1)), int(match2.group(2)), int(match2.group(3)))
        except ValueError:
            return None

    return None


@dataclass
class TrackedPolicyDocument:
    """Internal tracking record for an ingested policy document."""

    source_path: str
    file_name: str
    content_hash: str
    doc_id: str
    title: str
    owner: str
    version: str
    version_tuple: Tuple[int, ...]
    effective_from: str
    effective_date_obj: Optional[datetime.date]
    status: str
    sections: List[Dict[str, Any]] = field(default_factory=list)
    is_duplicate: bool = False
    duplicate_of: str = ""
    is_active_version: bool = False
    resolution_note: str = ""


class PolicyVersionManager:
    """Manages document deduplication, register reconciliation, and policy versioning."""

    def __init__(
        self,
        register: Optional[DocumentRegister] = None,
        as_of_date: Optional[Union[str, datetime.date]] = None,
    ) -> None:
        """Initialize PolicyVersionManager.

        Args:
            register: Optional DocumentRegister catalog containing official policy metadata.
            as_of_date: Evaluation date for effective version calculation.
                        Defaults to current calendar date (datetime.date.today()).
        """
        self.register = register or DocumentRegister()

        # Parse or default as_of_date
        if as_of_date is None:
            self.as_of_date = datetime.date.today()
        elif isinstance(as_of_date, datetime.date):
            self.as_of_date = as_of_date
        else:
            parsed = parse_date(str(as_of_date))
            if parsed is None:
                raise ValueError(f"Invalid as_of_date format: '{as_of_date}'. Expected 'YYYY-MM-DD'.")
            self.as_of_date = parsed

        # Tracking state
        self._tracked_docs: List[TrackedPolicyDocument] = []
        self._seen_hashes: Dict[str, str] = {}  # content_hash -> first source_path seen
        self._docs_by_id: Dict[str, List[TrackedPolicyDocument]] = {}

    def track_document(
        self,
        file_path: Union[str, Path],
        sections: Sequence[Dict[str, Any]],
        override_metadata: Optional[Dict[str, Any]] = None,
    ) -> TrackedPolicyDocument:
        """Register, deduplicate, and record an extracted policy document.

        Args:
            file_path: Path to document file.
            sections: Extracted policy sections from document parser.
            override_metadata: Optional manual metadata overrides.

        Returns:
            TrackedPolicyDocument containing resolved metadata and duplicate status.
        """
        path = Path(file_path)
        content_hash = compute_file_hash(path)
        file_name = path.name

        # 1. Content Hash Duplicate Detection
        is_dup = False
        dup_of = ""
        if content_hash in self._seen_hashes:
            is_dup = True
            dup_of = self._seen_hashes[content_hash]
        else:
            self._seen_hashes[content_hash] = str(path)

        # 2. Extract initial metadata from parsed sections
        extracted_doc_id = ""
        extracted_title = ""
        extracted_version = "1.0"
        extracted_date = ""

        if sections:
            first_sec = sections[0]
            extracted_doc_id = str(first_sec.get("doc_id", ""))
            extracted_title = str(first_sec.get("document_title", ""))
            extracted_version = str(first_sec.get("version", "1.0"))
            extracted_date = str(first_sec.get("effective_date", ""))

        # 3. Match against DocumentRegister
        reg_record: Optional[DocumentRecord] = None
        # Try matching by file name first
        reg_record = self.register.get_by_file_name(file_name)
        if reg_record is None and extracted_doc_id:
            # Fallback matching by doc_id
            candidates = self.register.get_by_doc_id(extracted_doc_id)
            if candidates:
                reg_record = candidates[0]

        # Reconcile metadata (priority: manual override > register > extracted)
        overrides = override_metadata or {}

        doc_id = overrides.get("doc_id") or (reg_record.doc_id if reg_record else extracted_doc_id) or f"DOC-{path.stem.upper()[:12]}"
        title = overrides.get("title") or (reg_record.title if reg_record else extracted_title) or path.stem.replace("_", " ").title()
        owner = overrides.get("owner") or (reg_record.owner if reg_record else "Corporate Policy")
        version = str(overrides.get("version") or (reg_record.version if reg_record else extracted_version) or "1.0")
        effective_from = str(overrides.get("effective_from") or (reg_record.effective_from if reg_record else extracted_date) or "")
        status = str(overrides.get("status") or (reg_record.status if reg_record else "active")).lower()

        # Parse date and version for deterministic comparison
        date_obj = parse_date(effective_from)
        ver_tuple = parse_version(version)

        tracked = TrackedPolicyDocument(
            source_path=str(path),
            file_name=file_name,
            content_hash=content_hash,
            doc_id=doc_id,
            title=title,
            owner=owner,
            version=version,
            version_tuple=ver_tuple,
            effective_from=effective_from,
            effective_date_obj=date_obj,
            status=status,
            sections=list(sections),
            is_duplicate=is_dup,
            duplicate_of=dup_of,
        )

        self._tracked_docs.append(tracked)
        self._docs_by_id.setdefault(doc_id, []).append(tracked)

        return tracked

    def resolve_active_versions(self) -> Dict[str, TrackedPolicyDocument]:
        """Resolve the single current active version for each unique doc_id as of as_of_date.

        Version Selection Rules:
        1. Duplicate Exclusion: Exact file duplicates are marked duplicate and never selected.
        2. Status Requirement: Document must have status in ('active', 'current').
           Inactive, archived, superseded, or draft documents are rejected.
        3. Effective Date Window: effective_from must be <= as_of_date.
           Documents with effective_from > as_of_date are classified as 'future_effective'
           and rejected from current index.
        4. Ranking Order:
           Among eligible versions for the same doc_id:
           - Primary: latest effective_from date (most recent past/present date).
           - Secondary: highest semantic version tuple (e.g. 2.1 > 2.0).
           - Tertiary: source path string tiebreaker.
        5. The top candidate is marked is_active_version=True.
           All other candidates for that doc_id are marked is_active_version=False (superseded/inactive).

        Returns:
            Dictionary mapping doc_id to its selected active TrackedPolicyDocument.
        """
        active_by_doc_id: Dict[str, TrackedPolicyDocument] = {}

        for doc_id, doc_list in self._docs_by_id.items():
            # Step 1: Filter to eligible candidates
            eligible_candidates: List[TrackedPolicyDocument] = []

            for doc in doc_list:
                if doc.is_duplicate:
                    doc.is_active_version = False
                    doc.resolution_note = f"Duplicate file of {doc.duplicate_of}"
                    continue

                if doc.status not in ("active", "current"):
                    doc.is_active_version = False
                    doc.resolution_note = f"Non-active status: '{doc.status}'"
                    continue

                # Check future effective date
                if doc.effective_date_obj is not None and doc.effective_date_obj > self.as_of_date:
                    doc.is_active_version = False
                    doc.resolution_note = f"Future effective date ({doc.effective_from}) exceeds as_of_date ({self.as_of_date})"
                    continue

                eligible_candidates.append(doc)

            if not eligible_candidates:
                # Mark all as inactive or future
                for doc in doc_list:
                    if not doc.resolution_note:
                        doc.resolution_note = "No eligible active version found"
                continue

            # Step 2: Sort eligible candidates deterministically
            # Default missing dates to ancient date for comparison
            epoch = datetime.date(1970, 1, 1)

            def sort_key(d: TrackedPolicyDocument) -> Tuple[datetime.date, Tuple[int, ...], str]:
                d_date = d.effective_date_obj if d.effective_date_obj is not None else epoch
                return (d_date, d.version_tuple, d.source_path)

            sorted_candidates = sorted(eligible_candidates, key=sort_key, reverse=True)

            # Selected winner
            selected_active = sorted_candidates[0]
            selected_active.is_active_version = True
            selected_active.resolution_note = f"Selected as current active version (v{selected_active.version}, effective {selected_active.effective_from})"
            active_by_doc_id[doc_id] = selected_active

            # Mark remaining candidates as superseded
            for sup_doc in sorted_candidates[1:]:
                sup_doc.is_active_version = False
                sup_doc.resolution_note = f"Superseded by v{selected_active.version} (effective {selected_active.effective_from})"

        return active_by_doc_id

    def get_indexable_policy_sections(self, include_superseded: bool = False) -> List[Dict[str, Any]]:
        """Return policy section dictionaries ready for indexing by PolicyRetrieverPipeline.

        Args:
            include_superseded: If False (default for production retrieval),
                                strictly excludes superseded, inactive, duplicate,
                                and future-effective policies.
                                If True, includes all non-duplicate sections with
                                an annotated 'is_active_version' boolean.

        Returns:
            List of section dictionaries matching the retrieval pipeline contract
            with rich provenance attached.
        """
        self.resolve_active_versions()
        output_sections: List[Dict[str, Any]] = []

        for doc in self._tracked_docs:
            if doc.is_duplicate:
                # Always omit exact duplicates
                continue

            if not include_superseded and not doc.is_active_version:
                # Skip superseded or inactive policies
                continue

            # Enrich each section with complete provenance
            for sec in doc.sections:
                sec_dict = dict(sec)
                sec_dict["doc_id"] = doc.doc_id
                sec_dict["document_title"] = doc.title
                sec_dict["version"] = doc.version
                sec_dict["effective_date"] = doc.effective_from
                # Additional provenance fields
                sec_dict["owner"] = doc.owner
                sec_dict["effective_from"] = doc.effective_from
                sec_dict["status"] = "active" if doc.is_active_version else doc.status
                sec_dict["content_hash"] = doc.content_hash
                sec_dict["source_file"] = doc.file_name
                sec_dict["is_active_version"] = doc.is_active_version
                output_sections.append(sec_dict)

        return output_sections

    def get_summary(self) -> Dict[str, Any]:
        """Return summary statistics of tracked documents and version resolutions."""
        self.resolve_active_versions()
        total_docs = len(self._tracked_docs)
        duplicates = sum(1 for d in self._tracked_docs if d.is_duplicate)
        active_docs = sum(1 for d in self._tracked_docs if d.is_active_version)
        superseded = sum(1 for d in self._tracked_docs if not d.is_duplicate and not d.is_active_version and "Superseded" in d.resolution_note)
        future_effective = sum(1 for d in self._tracked_docs if "Future effective" in d.resolution_note)
        inactive = sum(1 for d in self._tracked_docs if "Non-active" in d.resolution_note)

        return {
            "total_documents_scanned": total_docs,
            "unique_content_hashes": len(self._seen_hashes),
            "duplicate_files_detected": duplicates,
            "total_policy_ids": len(self._docs_by_id),
            "active_current_versions": active_docs,
            "superseded_versions_excluded": superseded,
            "future_effective_excluded": future_effective,
            "inactive_archived_excluded": inactive,
            "as_of_date": str(self.as_of_date),
        }
