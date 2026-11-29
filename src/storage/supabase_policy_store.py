"""
Supabase Storage Adapter for Enterprise Policy Copilot.

Provides robust, idempotent storage of synthetic policy chunks and dense 768-dimensional
embeddings in Supabase Postgres (`public.policy_chunks`).

Key Features:
- Lazy Model Loading: Does not automatically load or download embedding models at init.
- Precomputed Vector Support: Accepts precomputed 768-dim embeddings or computes them on-demand.
- Strict Dimensional & Finite Validation: Validates that vectors are exactly 768-dim and finite.
- Deterministic Idempotent Upsert: Generates stable UUIDv5 primary keys to prevent duplicate rows.
- Secure Credential Handling: Reads from environment variables without exposing secrets in logs.
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional, Sequence, Union
from urllib.parse import urlparse

import numpy as np

try:
    from dotenv import load_dotenv
    _HAS_DOTENV = True
except ImportError:
    _HAS_DOTENV = False

try:
    from supabase import Client, create_client
    _HAS_SUPABASE = True
except ImportError:
    Client = Any  # type: ignore[misc,assignment]
    create_client = None  # type: ignore[assignment]
    _HAS_SUPABASE = False

from src.retrieval.embeddings import embed_chunks, embed_texts, load_embedding_model, validate_embeddings

EXPECTED_EMBEDDING_DIM: int = 768
DEFAULT_TABLE_NAME: str = "policy_chunks"
DEFAULT_EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-mpnet-base-v2"


def generate_deterministic_id(
    doc_id: str,
    version: str,
    chunk_id: Optional[str] = None,
    section_heading: str = "",
    chunk_text: str = "",
) -> str:
    """Generate a stable, deterministic UUIDv5 primary key for a policy chunk.

    Combines document identifier, policy version, and chunk identifier under a standard
    DNS namespace. The exact same document version and chunk always yields the exact same
    UUID, ensuring repeatable upserts without duplicate database rows.

    Args:
        doc_id: Policy document ID (e.g. 'POL-AL-001').
        version: Policy document version string (e.g. '2.0').
        chunk_id: Explicit chunk identifier if available.
        section_heading: Optional section title for fallback uniqueness.
        chunk_text: Optional chunk content for fallback uniqueness.

    Returns:
        Canonical 36-character UUID string (e.g. '8a7daf05-9f91-4cb6-9dc9-ee3a669c7961').
    """
    clean_doc = str(doc_id or "").strip()
    clean_ver = str(version or "").strip()
    clean_cid = str(chunk_id or "").strip()

    if clean_cid:
        canonical_key = f"{clean_doc}:{clean_ver}:{clean_cid}"
    else:
        # Fallback using heading and text snippet to maintain deterministic stability
        text_snippet = str(chunk_text or "").strip()[:80]
        canonical_key = f"{clean_doc}:{clean_ver}:{section_heading}:{text_snippet}"

    return str(uuid.uuid5(uuid.NAMESPACE_DNS, canonical_key))


class SupabasePolicyStore:
    """Dedicated Supabase client adapter for storing and querying synthetic policy chunks."""

    def __init__(
        self,
        client: Optional[Any] = None,
        url: Optional[str] = None,
        key: Optional[str] = None,
        table_name: str = DEFAULT_TABLE_NAME,
        embedding_model: Optional[Any] = None,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME,
        load_env: bool = True,
    ) -> None:
        """Initialize SupabasePolicyStore without loading heavy model weights.

        Args:
            client: Pre-configured Supabase client instance (useful for mocks or tests).
            url: Supabase project URL (optional, defaults to SUPABASE_URL env var).
            key: Supabase API key (optional, defaults to SUPABASE_SERVICE_ROLE_KEY or SUPABASE_KEY).
            table_name: Target Postgres table name (default 'policy_chunks').
            embedding_model: Optional pre-loaded embedding model instance.
            embedding_model_name: Model identifier used only when embeddings need on-demand computation.
            load_env: Whether to automatically load .env if environment variables are not set.
        """
        self.table_name: str = table_name
        self.embedding_model_name: str = embedding_model_name
        # Keep embedding model lazy: do NOT load or download at initialization time
        self._embedding_model: Optional[Any] = embedding_model

        if client is not None:
            self.client = client
            self._masked_url = "custom-client"
        else:
            if not _HAS_SUPABASE or create_client is None:
                raise ImportError(
                    "The 'supabase' Python package is required. Install it using 'pip install supabase'."
                )

            # Load environment variables if dotenv is available and requested
            if _HAS_DOTENV and load_env:
                load_dotenv()

            resolved_url = url or os.getenv("SUPABASE_URL")
            resolved_key = (
                key
                or os.getenv("SUPABASE_SERVICE_ROLE_KEY")
                or os.getenv("SUPABASE_KEY")
            )

            if not resolved_url or not resolved_key:
                raise ValueError(
                    "Supabase credentials not configured. Please provide 'url' and 'key' parameters "
                    "or set the 'SUPABASE_URL' and 'SUPABASE_SERVICE_ROLE_KEY' environment variables."
                )

            self.client = create_client(resolved_url.strip(), resolved_key.strip())

            # Safely mask URL for repr/logging without exposing secrets
            parsed = urlparse(resolved_url.strip())
            self._masked_url = f"{parsed.scheme}://{parsed.netloc}"

    def __repr__(self) -> str:
        """Return a sanitized string representation without exposing sensitive keys."""
        return f"SupabasePolicyStore(table='{self.table_name}', url='{self._masked_url}')"

    def get_or_load_embedding_model(self) -> Any:
        """Retrieve the embedding model, lazily loading it only when strictly needed."""
        if self._embedding_model is None:
            self._embedding_model = load_embedding_model(self.embedding_model_name)
        return self._embedding_model

    def validate_embeddings_matrix(
        self,
        embeddings: Union[np.ndarray, Sequence[Sequence[float]]],
        expected_count: Optional[int] = None,
    ) -> np.ndarray:
        """Validate that embeddings have exactly 768 dimensions and contain only finite values.

        Args:
            embeddings: 2D NumPy array or sequence of float lists.
            expected_count: Expected number of rows (chunks count).

        Returns:
            Validated float32 2D NumPy array with shape (N, 768).

        Raises:
            ValueError: If array is invalid, has non-finite values, or dimension != 768.
        """
        if not isinstance(embeddings, np.ndarray):
            try:
                embeddings_arr = np.array(embeddings, dtype=np.float32)
            except Exception as e:
                raise ValueError(f"Could not convert embeddings to NumPy float32 array: {e}") from e
        else:
            embeddings_arr = embeddings.astype(np.float32)

        validate_embeddings(embeddings_arr, expected_dim=EXPECTED_EMBEDDING_DIM)

        if expected_count is not None and embeddings_arr.shape[0] != expected_count:
            raise ValueError(
                f"Embedding count ({embeddings_arr.shape[0]}) does not match chunk count ({expected_count})."
            )

        return embeddings_arr

    def prepare_records(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """Map chunks and validated 768-dim embeddings into target table record dictionaries.

        Args:
            chunks: List of chunk dictionaries containing metadata.
            embeddings: Validated 2D NumPy array of shape (len(chunks), 768).

        Returns:
            List of record dictionaries formatted for the public.policy_chunks table.
        """
        records: List[Dict[str, Any]] = []

        for i, chunk in enumerate(chunks):
            doc_id = str(chunk.get("doc_id", "")).strip()
            version = str(chunk.get("version", "1.0")).strip()
            chunk_id = chunk.get("chunk_id")
            section_heading = str(chunk.get("section_heading", "")).strip()
            chunk_text = str(chunk.get("chunk_text", "")).strip()

            record_id = generate_deterministic_id(
                doc_id=doc_id,
                version=version,
                chunk_id=str(chunk_id) if chunk_id is not None else None,
                section_heading=section_heading,
                chunk_text=chunk_text,
            )

            # Convert embedding row to standard Python float list
            vec_list = [float(v) for v in embeddings[i]]

            records.append({
                "id": record_id,
                "doc_id": doc_id,
                "document_title": str(chunk.get("document_title", "")).strip(),
                "section_heading": section_heading,
                "chunk_text": chunk_text,
                "version": version,
                "effective_date": chunk.get("effective_date") or None,
                "status": str(chunk.get("status", "active")).strip(),
                "embedding": vec_list,
            })

        return records

    def store_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: Optional[Union[np.ndarray, Sequence[Sequence[float]]]] = None,
        batch_size: int = 50,
    ) -> int:
        """Store policy chunks and their 768-dim embeddings in Supabase idempotently.

        Supports precomputed embeddings. If embeddings are omitted (None), lazily reuses
        the existing `embed_chunks()` module to generate them.

        Args:
            chunks: List of chunk dictionaries to store.
            embeddings: Optional precomputed embeddings of shape (len(chunks), 768).
            batch_size: Number of records per upsert API request.

        Returns:
            Total count of rows upserted.

        Raises:
            ValueError: If chunks or embeddings fail validation.
        """
        if not chunks:
            return 0

        if not isinstance(chunks, list):
            raise ValueError(f"chunks must be a list of dictionaries, got {type(chunks)}.")

        # 1. Resolve or compute embeddings
        if embeddings is None:
            # Lazy model loading: model is only loaded here when embeddings are missing
            model = self.get_or_load_embedding_model()
            text_key = "chunk_text" if "chunk_text" in chunks[0] else ("retrieval_text" if "retrieval_text" in chunks[0] else "content")
            emb_res = embed_chunks(
                chunks=chunks,
                model=model,
                text_key=text_key,
                normalize=True,
            )
            embeddings_arr = emb_res["embeddings"]
        else:
            embeddings_arr = embeddings

        # 2. Strict dimension & finite validation (must be finite and 768-dim)
        validated_embeddings = self.validate_embeddings_matrix(
            embeddings=embeddings_arr,
            expected_count=len(chunks),
        )

        # 3. Format records with deterministic UUID primary keys
        records = self.prepare_records(chunks=chunks, embeddings=validated_embeddings)

        # 4. Perform idempotent upsert in batches
        total_stored = 0
        step = max(1, batch_size)

        for i in range(0, len(records), step):
            batch = records[i : i + step]
            # on_conflict="id" ensures repeatable execution without duplicate records
            res = self.client.table(self.table_name).upsert(batch, on_conflict="id").execute()
            if hasattr(res, "data") and res.data:
                total_stored += len(res.data)
            else:
                total_stored += len(batch)

        return total_stored

    def fetch_chunks(
        self,
        doc_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch stored policy chunk records from Supabase.

        Args:
            doc_id: Optional document ID to filter records by.
            limit: Maximum records to return.

        Returns:
            List of record dictionaries.
        """
        query = self.client.table(self.table_name).select("*")
        if doc_id:
            query = query.eq("doc_id", doc_id)
        res = query.limit(limit).execute()
        return list(res.data or [])

    def count_chunks(self, doc_id: Optional[str] = None) -> int:
        """Count policy chunk records currently stored in Supabase.

        Args:
            doc_id: Optional document ID to filter by.

        Returns:
            Integer count of matching records.
        """
        query = self.client.table(self.table_name).select("id", count="exact")
        if doc_id:
            query = query.eq("doc_id", doc_id)
        res = query.execute()
        if hasattr(res, "count") and res.count is not None:
            return int(res.count)
        return len(res.data or [])

    def delete_chunks(self, doc_id: str) -> int:
        """Delete synthetic policy chunk records by document ID.

        Args:
            doc_id: Policy document ID to remove.

        Returns:
            Number of rows deleted.
        """
        if not doc_id or not isinstance(doc_id, str):
            raise ValueError("doc_id must be a non-empty string.")

        res = self.client.table(self.table_name).delete().eq("doc_id", doc_id).execute()
        return len(res.data or [])

    def search_similar(
        self,
        query: Optional[str] = None,
        query_embedding: Optional[Union[np.ndarray, Sequence[float]]] = None,
        top_k: int = 5,
        filter_active_only: bool = True,
        filter_doc_id: Optional[str] = None,
        function_name: str = "match_policy_chunks",
        fallback_to_client: bool = False,
    ) -> List[Dict[str, Any]]:
        """Search for policy chunks similar to a natural query or precomputed embedding.

        Calls the Supabase pgvector RPC function (`match_policy_chunks`) using cosine similarity.
        By default, restricts results to active policies (`status = 'active'`).

        Note on version-filtering:
            `filter_active_only` operates on the database `status` column only (`status = 'active'`).
            It excludes superseded or inactive policy versions from normal employee-facing answers.
            It does not independently perform multi-version date arithmetic or compare effective dates
            across documents.

        Args:
            query: Natural language policy query string.
            query_embedding: Precomputed 768-dimensional query vector.
            top_k: Number of nearest chunks to return (match_count). Must be > 0.
            filter_active_only: When True (default), only searches records where status is 'active'.
                                Set to False only for administrative or historical audit queries.
            filter_doc_id: Optional document ID to restrict search to a single policy document.
            function_name: Name of the Supabase SQL RPC function (default 'match_policy_chunks').
            fallback_to_client: If True and the database RPC function is missing, computes
                                cosine similarity client-side over fetched candidate records.

        Returns:
            List of matching chunk dictionaries containing metadata and a 'similarity' score,
            ordered by similarity descending.

        Raises:
            ValueError: If inputs, dimensions, or finite validations fail, or top_k <= 0.
            RuntimeError: If Supabase RPC execution fails.
        """
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        # 1. Resolve query embedding
        if query_embedding is None:
            if not query or not isinstance(query, str) or not query.strip():
                raise ValueError(
                    "Either a non-empty string 'query' or a precomputed 'query_embedding' must be provided."
                )
            model = self.get_or_load_embedding_model()
            emb_matrix, _ = embed_texts([query.strip()], model=model, normalize=True)
            query_vec = emb_matrix[0]
        else:
            try:
                vec_arr = np.array(query_embedding, dtype=np.float32)
            except Exception as e:
                raise ValueError(f"Could not convert query_embedding to NumPy float32 array: {e}") from e

            if vec_arr.ndim == 2:
                if vec_arr.shape[0] != 1:
                    raise ValueError(f"query_embedding 2D array must have shape (1, 768), got {vec_arr.shape}.")
                vec_arr = vec_arr[0]
            elif vec_arr.ndim != 1:
                raise ValueError(f"query_embedding must be a 1D or 2D vector, got {vec_arr.ndim}D array.")

            if vec_arr.shape != (EXPECTED_EMBEDDING_DIM,):
                raise ValueError(
                    f"Query embedding dimension mismatch: expected ({EXPECTED_EMBEDDING_DIM},), got {vec_arr.shape}."
                )

            if not np.all(np.isfinite(vec_arr)):
                raise ValueError("Query embedding contains non-finite values (NaN or Inf).")

            norm = np.linalg.norm(vec_arr)
            if norm == 0:
                raise ValueError("Query embedding vector norm is zero.")
            query_vec = vec_arr / norm

        vec_list = [float(x) for x in query_vec]

        params = {
            "query_embedding": vec_list,
            "match_count": top_k,
            "filter_active_only": bool(filter_active_only),
            "filter_doc_id": filter_doc_id.strip() if filter_doc_id else None,
        }

        # 2. Call Supabase RPC
        try:
            res = self.client.rpc(function_name, params).execute()
            data = list(res.data or [])
            data.sort(key=lambda r: float(r.get("similarity", 0.0)), reverse=True)
            return data
        except Exception as err:
            err_msg = str(err)
            if "PGRST202" in err_msg or "Could not find the function" in err_msg:
                if fallback_to_client:
                    return self._fallback_client_similarity_search(
                        query_vec=query_vec,
                        top_k=top_k,
                        filter_active_only=filter_active_only,
                        filter_doc_id=filter_doc_id,
                    )
                raise RuntimeError(
                    f"Supabase RPC function '{function_name}' was not found in schema cache (PGRST202). "
                    "Please execute the SQL script in docs/supabase_match_policy_chunks.sql in your "
                    "Supabase Dashboard SQL Editor to create the function."
                ) from err
            raise RuntimeError(f"Supabase vector search RPC failed: {err}") from err

    def _fallback_client_similarity_search(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        filter_active_only: bool = True,
        filter_doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fallback client-side cosine similarity search over stored records.

        Used only when explicitly permitted via fallback_to_client=True and the database RPC
        is not yet created in Supabase.
        """
        import json

        query = self.client.table(self.table_name).select("*")
        if filter_doc_id:
            query = query.eq("doc_id", filter_doc_id)
        if filter_active_only:
            query = query.eq("status", "active")

        res = query.limit(100).execute()
        rows = list(res.data or [])
        scored_results: List[Dict[str, Any]] = []

        for row in rows:
            emb_raw = row.get("embedding")
            if emb_raw is None:
                continue
            if isinstance(emb_raw, str):
                vec = np.array(json.loads(emb_raw), dtype=np.float32)
            else:
                vec = np.array(emb_raw, dtype=np.float32)

            if vec.shape != (EXPECTED_EMBEDDING_DIM,) or not np.all(np.isfinite(vec)):
                continue

            v_norm = np.linalg.norm(vec)
            if v_norm > 0:
                vec = vec / v_norm
            similarity = float(np.dot(query_vec, vec))

            scored_row = {
                "id": row.get("id"),
                "doc_id": row.get("doc_id"),
                "document_title": row.get("document_title"),
                "section_heading": row.get("section_heading"),
                "chunk_text": row.get("chunk_text"),
                "version": row.get("version"),
                "effective_date": row.get("effective_date"),
                "status": row.get("status"),
                "similarity": round(similarity, 6),
            }
            scored_results.append(scored_row)

        scored_results.sort(key=lambda r: r["similarity"], reverse=True)
        return scored_results[:top_k]
