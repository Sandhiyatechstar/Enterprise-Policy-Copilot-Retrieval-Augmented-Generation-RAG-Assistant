"""
Synthetic Document Register for Enterprise Policy Copilot.

Manages policy catalog metadata records including:
- doc_id: Unique policy document code (e.g. 'POL-AL-001')
- title: Official title of the policy
- owner: Department or custodian (e.g. 'Human Resources')
- version: Semantic version string (e.g. '2.1')
- effective_from: ISO 8601 effective date string ('YYYY-MM-DD')
- status: Document status ('active', 'inactive', 'superseded', 'draft', 'archived')
- file_name: Associated file name in the storage repository
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union


@dataclass
class DocumentRecord:
    """Represents a validated document record in the policy register."""

    doc_id: str
    title: str
    owner: str
    version: str
    effective_from: str
    status: str
    file_name: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and clean record fields."""
        self.doc_id = str(self.doc_id).strip()
        self.title = str(self.title).strip()
        self.owner = str(self.owner).strip()
        self.version = str(self.version).strip()
        self.effective_from = str(self.effective_from).strip()
        self.status = str(self.status).strip().lower()
        self.file_name = str(self.file_name).strip()

        if not self.doc_id:
            raise ValueError("DocumentRecord must have a non-empty 'doc_id'.")
        if not self.file_name:
            raise ValueError("DocumentRecord must have a non-empty 'file_name'.")

    def to_dict(self) -> Dict[str, Any]:
        """Convert record to dictionary."""
        d = asdict(self)
        extra = d.pop("extra", {})
        d.update(extra)
        return d

    @property
    def is_active(self) -> bool:
        """Check if document record status is active/current."""
        return self.status in ("active", "current")


class DocumentRegister:
    """Policy metadata catalog loader and indexer."""

    def __init__(self, records: Optional[Sequence[DocumentRecord]] = None) -> None:
        """Initialize DocumentRegister with optional records."""
        self._records_by_doc_id: Dict[str, List[DocumentRecord]] = {}
        self._records_by_file_name: Dict[str, DocumentRecord] = {}
        self._all_records: List[DocumentRecord] = []

        if records:
            for rec in records:
                self.add_record(rec)

    def add_record(self, record: DocumentRecord) -> None:
        """Add a document record to the register."""
        if not isinstance(record, DocumentRecord):
            raise ValueError(f"Expected DocumentRecord instance, got {type(record)}")

        self._all_records.append(record)
        self._records_by_doc_id.setdefault(record.doc_id, []).append(record)
        self._records_by_file_name[record.file_name.lower()] = record
        # Also map without directory prefix
        bare_name = Path(record.file_name).name.lower()
        self._records_by_file_name[bare_name] = record

    def get_by_file_name(self, file_name_or_path: Union[str, Path]) -> Optional[DocumentRecord]:
        """Lookup record by exact file name or relative path."""
        name = str(file_name_or_path).strip().lower()
        if name in self._records_by_file_name:
            return self._records_by_file_name[name]
        bare = Path(name).name.lower()
        return self._records_by_file_name.get(bare)

    def get_by_doc_id(self, doc_id: str) -> List[DocumentRecord]:
        """Return all registered versions of a given doc_id."""
        return list(self._records_by_doc_id.get(doc_id.strip(), []))

    @property
    def all_records(self) -> List[DocumentRecord]:
        """Return a copy of all registered document records."""
        return list(self._all_records)

    def __len__(self) -> int:
        return len(self._all_records)

    def __iter__(self) -> Iterator[DocumentRecord]:
        return iter(self._all_records)

    @classmethod
    def from_dict_list(cls, data: Sequence[Dict[str, Any]]) -> DocumentRegister:
        """Construct DocumentRegister from a list of dictionaries."""
        records: List[DocumentRecord] = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"Item at index {i} is not a dictionary.")

            # Required schema keys with sensible defaults if missing
            doc_id = item.get("doc_id") or item.get("document_id") or ""
            title = item.get("title") or item.get("document_title") or ""
            owner = item.get("owner") or item.get("department") or "Unknown"
            version = str(item.get("version") or "1.0")
            effective_from = item.get("effective_from") or item.get("effective_date") or ""
            status = item.get("status") or "active"
            file_name = item.get("file_name") or item.get("filename") or ""

            extra = {k: v for k, v in item.items() if k not in {
                "doc_id", "document_id", "title", "document_title", "owner",
                "department", "version", "effective_from", "effective_date",
                "status", "file_name", "filename"
            }}

            rec = DocumentRecord(
                doc_id=doc_id,
                title=title,
                owner=owner,
                version=version,
                effective_from=effective_from,
                status=status,
                file_name=file_name,
                extra=extra,
            )
            records.append(rec)

        return cls(records)

    @classmethod
    def load_json(cls, file_path: Union[str, Path]) -> DocumentRegister:
        """Load register from a JSON file."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Register JSON file not found: {file_path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError(f"Expected a list of records in JSON register, got {type(data)}")

        return cls.from_dict_list(data)

    @classmethod
    def load_csv(cls, file_path: Union[str, Path]) -> DocumentRegister:
        """Load register from a CSV file."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Register CSV file not found: {file_path}")

        records: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(dict(row))

        return cls.from_dict_list(records)
