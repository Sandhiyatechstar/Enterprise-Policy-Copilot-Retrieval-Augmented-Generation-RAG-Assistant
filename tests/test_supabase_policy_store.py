"""
Unit Tests for Supabase Policy Storage Adapter.

Tests offline functionality using mock clients and mock embedding models:
- Safe environment credential resolution and credential masking in string representations
- Lazy embedding model loading (model is never loaded or downloaded during initialization)
- Stable, deterministic UUIDv5 primary key generation
- Strict 768-dimensional and finite validation on embeddings
- Idempotent upsert with on_conflict="id"
- Storage with precomputed vectors vs on-demand embedding computation
- Batching, querying, counting, and deletion operations
"""

from __future__ import annotations

import os
import unittest
import uuid
from unittest.mock import MagicMock, patch

import numpy as np

from src.storage.supabase_policy_store import (
    DEFAULT_TABLE_NAME,
    EXPECTED_EMBEDDING_DIM,
    SupabasePolicyStore,
    generate_deterministic_id,
)


class MockEmbeddingModel768:
    """Fast local mock model generating deterministic 768-dimensional vectors."""

    def __init__(self, dimension: int = EXPECTED_EMBEDDING_DIM):
        self.dimension = dimension

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        embeddings = []
        for t in texts:
            # Deterministic pseudo-random seed based on string length
            vec = np.zeros(self.dimension, dtype=np.float32)
            vec[len(t) % self.dimension] = 1.0
            vec[(len(t) * 3) % self.dimension] = 0.5
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec)
        return np.array(embeddings, dtype=np.float32)


class TestSupabasePolicyStore(unittest.TestCase):
    """Offline unit test suite for SupabasePolicyStore."""

    def setUp(self) -> None:
        self.mock_client = MagicMock()
        self.mock_table = MagicMock()
        self.mock_client.table.return_value = self.mock_table

    # ==========================================================
    # 1. INITIALIZATION & CREDENTIAL SAFETY
    # ==========================================================

    def test_init_with_provided_client(self) -> None:
        """Store can be initialized directly with an existing client object."""
        store = SupabasePolicyStore(client=self.mock_client, table_name="custom_chunks")
        self.assertEqual(store.table_name, "custom_chunks")
        self.assertEqual(store.client, self.mock_client)
        self.assertIsNone(store._embedding_model)

    def test_init_reads_from_env_vars(self) -> None:
        """Store resolves SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY from environment."""
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://testproject.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-service-key-secret-12345",
        }), patch("src.storage.supabase_policy_store.create_client") as mock_create:
            mock_create.return_value = self.mock_client
            store = SupabasePolicyStore()

            mock_create.assert_called_once_with(
                "https://testproject.supabase.co",
                "test-service-key-secret-12345",
            )
            self.assertEqual(store.client, self.mock_client)
            # Ensure URL is masked and secret key is never present in repr
            self.assertIn("https://testproject.supabase.co", repr(store))
            self.assertNotIn("test-service-key", repr(store))

    def test_missing_credentials_raises_value_error(self) -> None:
        """Store raises clear ValueError when credentials are missing."""
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError) as ctx:
                SupabasePolicyStore(load_env=False)
            self.assertIn("Supabase credentials not configured", str(ctx.exception))

    def test_repr_masks_credentials(self) -> None:
        """__repr__ never exposes secret keys."""
        store = SupabasePolicyStore(client=self.mock_client, table_name="policy_chunks")
        repr_str = repr(store)
        self.assertIn("policy_chunks", repr_str)
        self.assertNotIn("key", repr_str.lower())

    def test_lazy_embedding_model_not_loaded_at_init(self) -> None:
        """No embedding model is loaded or downloaded when storage class initializes."""
        store = SupabasePolicyStore(client=self.mock_client)
        self.assertIsNone(store._embedding_model)

    # ==========================================================
    # 2. DETERMINISTIC UUID GENERATION
    # ==========================================================

    def test_deterministic_id_stability(self) -> None:
        """Exact same document, version, and chunk produces identical UUIDv5."""
        id1 = generate_deterministic_id(
            doc_id="POL-AL-001",
            version="2.0",
            chunk_id="chunk_01",
            section_heading="1. Entitlement",
        )
        id2 = generate_deterministic_id(
            doc_id="POL-AL-001",
            version="2.0",
            chunk_id="chunk_01",
            section_heading="1. Entitlement",
        )
        self.assertEqual(id1, id2)
        # Verify valid UUID format
        parsed_uuid = uuid.UUID(id1)
        self.assertEqual(parsed_uuid.version, 5)

    def test_deterministic_id_uniqueness(self) -> None:
        """Different document, version, or chunk produces distinct UUIDs."""
        id_v2 = generate_deterministic_id("POL-AL-001", "2.0", "chunk_01")
        id_v1 = generate_deterministic_id("POL-AL-001", "1.0", "chunk_01")
        id_c2 = generate_deterministic_id("POL-AL-001", "2.0", "chunk_02")
        id_te = generate_deterministic_id("POL-TE-002", "2.0", "chunk_01")

        self.assertNotEqual(id_v2, id_v1)
        self.assertNotEqual(id_v2, id_c2)
        self.assertNotEqual(id_v2, id_te)

    # ==========================================================
    # 3. STRICT 768-DIMENSION & FINITE VALIDATION
    # ==========================================================

    def test_validate_embeddings_passes_768_dim(self) -> None:
        """Validation succeeds for finite 768-dimensional matrices."""
        store = SupabasePolicyStore(client=self.mock_client)
        valid_vecs = np.ones((3, EXPECTED_EMBEDDING_DIM), dtype=np.float32)
        res = store.validate_embeddings_matrix(valid_vecs, expected_count=3)
        self.assertEqual(res.shape, (3, 768))

    def test_validate_embeddings_fails_wrong_dimensions(self) -> None:
        """Validation raises ValueError for dimensions other than 768 (e.g. 64 or 384)."""
        store = SupabasePolicyStore(client=self.mock_client)

        wrong_dim_64 = np.ones((2, 64), dtype=np.float32)
        with self.assertRaises(ValueError) as ctx64:
            store.validate_embeddings_matrix(wrong_dim_64)
        self.assertIn("mismatch", str(ctx64.exception).lower())

        wrong_dim_384 = np.ones((2, 384), dtype=np.float32)
        with self.assertRaises(ValueError) as ctx384:
            store.validate_embeddings_matrix(wrong_dim_384)
        self.assertIn("mismatch", str(ctx384.exception).lower())

    def test_validate_embeddings_fails_non_finite_values(self) -> None:
        """Validation raises ValueError if embeddings contain NaN or Inf."""
        store = SupabasePolicyStore(client=self.mock_client)

        nan_vecs = np.ones((2, EXPECTED_EMBEDDING_DIM), dtype=np.float32)
        nan_vecs[0, 10] = np.nan
        with self.assertRaises(ValueError) as ctx_nan:
            store.validate_embeddings_matrix(nan_vecs)
        self.assertIn("non-finite", str(ctx_nan.exception).lower())

        inf_vecs = np.ones((2, EXPECTED_EMBEDDING_DIM), dtype=np.float32)
        inf_vecs[1, 20] = np.inf
        with self.assertRaises(ValueError) as ctx_inf:
            store.validate_embeddings_matrix(inf_vecs)
        self.assertIn("non-finite", str(ctx_inf.exception).lower())

    # ==========================================================
    # 4. STORAGE WITH PRECOMPUTED VECTORS & IDEMPOTENCE
    # ==========================================================

    def test_store_chunks_with_precomputed_embeddings(self) -> None:
        """Storing chunks with precomputed 768-dim embeddings calls upsert with on_conflict='id'."""
        store = SupabasePolicyStore(client=self.mock_client, table_name="policy_chunks")

        chunks = [
            {
                "chunk_id": "chunk_al_01",
                "doc_id": "POL-AL-001",
                "document_title": "Annual Leave Policy",
                "section_heading": "1. Entitlement",
                "chunk_text": "Employees receive 25 days annual leave.",
                "version": "2.0",
                "effective_date": "2024-06-01",
                "status": "active",
            }
        ]
        precomputed_vecs = np.random.randn(1, EXPECTED_EMBEDDING_DIM).astype(np.float32)
        # Normalize
        precomputed_vecs = precomputed_vecs / np.linalg.norm(precomputed_vecs, axis=1, keepdims=True)

        mock_query = MagicMock()
        mock_query.execute.return_value = MagicMock(data=[{"id": "test-uuid"}])
        self.mock_table.upsert.return_value = mock_query

        count = store.store_chunks(chunks, embeddings=precomputed_vecs)

        self.assertEqual(count, 1)
        self.mock_client.table.assert_called_with("policy_chunks")

        # Verify upsert call
        self.mock_table.upsert.assert_called_once()
        call_args, call_kwargs = self.mock_table.upsert.call_args
        self.assertEqual(call_kwargs.get("on_conflict"), "id")

        inserted_records = call_args[0]
        self.assertEqual(len(inserted_records), 1)
        rec = inserted_records[0]

        # Verify mapped fields
        self.assertEqual(rec["doc_id"], "POL-AL-001")
        self.assertEqual(rec["document_title"], "Annual Leave Policy")
        self.assertEqual(rec["section_heading"], "1. Entitlement")
        self.assertEqual(rec["chunk_text"], "Employees receive 25 days annual leave.")
        self.assertEqual(rec["version"], "2.0")
        self.assertEqual(rec["effective_date"], "2024-06-01")
        self.assertEqual(rec["status"], "active")
        self.assertIsInstance(rec["embedding"], list)
        self.assertEqual(len(rec["embedding"]), EXPECTED_EMBEDDING_DIM)

        # Expected deterministic ID
        expected_id = generate_deterministic_id("POL-AL-001", "2.0", "chunk_al_01")
        self.assertEqual(rec["id"], expected_id)

    def test_repeatable_insertion_stability(self) -> None:
        """Calling store_chunks twice on the same chunk produces the exact same primary key ID."""
        store = SupabasePolicyStore(client=self.mock_client)
        chunk = {
            "chunk_id": "repeat_chunk_01",
            "doc_id": "POL-TE-002",
            "document_title": "Travel and Expense Policy",
            "version": "1.5",
            "section_heading": "2. Limits",
            "chunk_text": "Dinner reimbursement limit is $50.00.",
        }
        vecs = np.ones((1, EXPECTED_EMBEDDING_DIM), dtype=np.float32)

        records_run_1 = store.prepare_records([chunk], vecs)
        records_run_2 = store.prepare_records([chunk], vecs)

        self.assertEqual(records_run_1[0]["id"], records_run_2[0]["id"])

    # ==========================================================
    # 5. ON-DEMAND EMBEDDING REUSE
    # ==========================================================

    def test_store_chunks_reuses_existing_embedding_function_when_missing(self) -> None:
        """When embeddings=None, reuses embed_chunks with provided embedding model."""
        mock_model = MockEmbeddingModel768(dimension=EXPECTED_EMBEDDING_DIM)
        store = SupabasePolicyStore(
            client=self.mock_client,
            embedding_model=mock_model,
        )

        chunks = [
            {
                "chunk_id": "chunk_auto_01",
                "doc_id": "POL-RW-001",
                "document_title": "Remote Work Policy",
                "section_heading": "1. Scope",
                "chunk_text": "All full-time employees are eligible for remote work.",
                "version": "2.0",
            }
        ]

        mock_query = MagicMock()
        mock_query.execute.return_value = MagicMock(data=[{"id": "auto-uuid"}])
        self.mock_table.upsert.return_value = mock_query

        count = store.store_chunks(chunks, embeddings=None)
        self.assertEqual(count, 1)

        # Verify 768-dim embeddings were generated
        call_args, call_kwargs = self.mock_table.upsert.call_args
        rec = call_args[0][0]
        self.assertEqual(len(rec["embedding"]), EXPECTED_EMBEDDING_DIM)

    # ==========================================================
    # 6. BATCHING & QUERY OPERATIONS
    # ==========================================================

    def test_batching_multiple_records(self) -> None:
        """Store breaks large lists of chunks into batches."""
        store = SupabasePolicyStore(client=self.mock_client)
        chunks = [
            {
                "chunk_id": f"c_{i}",
                "doc_id": "POL-TEST",
                "version": "1.0",
                "chunk_text": f"Text chunk {i}",
            }
            for i in range(5)
        ]
        vecs = np.ones((5, EXPECTED_EMBEDDING_DIM), dtype=np.float32)

        mock_query = MagicMock()
        mock_query.execute.return_value = MagicMock(data=[{}])
        self.mock_table.upsert.return_value = mock_query

        # Batch size of 2 -> 5 chunks should result in 3 upsert calls (2, 2, 1)
        store.store_chunks(chunks, embeddings=vecs, batch_size=2)
        self.assertEqual(self.mock_table.upsert.call_count, 3)

    def test_fetch_chunks(self) -> None:
        """fetch_chunks constructs valid select query."""
        store = SupabasePolicyStore(client=self.mock_client)

        mock_query = MagicMock()
        mock_query.limit.return_value = mock_query
        mock_query.execute.return_value = MagicMock(data=[{"doc_id": "POL-AL-001"}])

        mock_select = MagicMock()
        mock_select.eq.return_value = mock_query
        mock_select.limit.return_value = mock_query
        self.mock_table.select.return_value = mock_select

        res = store.fetch_chunks(doc_id="POL-AL-001", limit=10)
        self.assertEqual(len(res), 1)
        self.mock_table.select.assert_called_with("*")
        mock_select.eq.assert_called_with("doc_id", "POL-AL-001")

    def test_count_chunks(self) -> None:
        """count_chunks returns total count."""
        store = SupabasePolicyStore(client=self.mock_client)

        mock_query = MagicMock()
        mock_query.execute.return_value = MagicMock(count=42, data=[])
        self.mock_table.select.return_value = mock_query

        total = store.count_chunks()
        self.assertEqual(total, 42)
        self.mock_table.select.assert_called_with("id", count="exact")

    def test_delete_chunks(self) -> None:
        """delete_chunks filters by doc_id."""
        store = SupabasePolicyStore(client=self.mock_client)

        mock_query = MagicMock()
        mock_query.execute.return_value = MagicMock(data=[{"id": "1"}])
        self.mock_table.delete.return_value = mock_query
        mock_query.eq.return_value = mock_query

        deleted = store.delete_chunks("POL-OLD-999")
        self.assertEqual(deleted, 1)
        mock_query.eq.assert_called_with("doc_id", "POL-OLD-999")


class TestCopilotSupabaseBridge(unittest.TestCase):
    """Test optional EnterprisePolicyCopilot.sync_to_supabase bridge."""

    def test_sync_before_indexing_raises_runtime_error(self) -> None:
        """Calling sync_to_supabase before loading sections raises RuntimeError."""
        from src.pipeline import EnterprisePolicyCopilot

        copilot = EnterprisePolicyCopilot(
            embedding_model=MockEmbeddingModel768(),
        )
        with self.assertRaises(RuntimeError) as ctx:
            copilot.sync_to_supabase()
        self.assertIn("No indexed policy chunks", str(ctx.exception))

    def test_sync_to_supabase_calls_store(self) -> None:
        """sync_to_supabase passes active chunks to SupabasePolicyStore."""
        from src.pipeline import EnterprisePolicyCopilot

        mock_model = MockEmbeddingModel768(768)
        copilot = EnterprisePolicyCopilot(
            embedding_model=mock_model,
        )

        test_sections = [
            {
                "doc_id": "POL-SYN-001",
                "document_title": "Synthetic Leave Policy",
                "section_heading": "1. Annual Leave",
                "section_content": "Full-time employees receive 25 days of paid annual leave.",
                "version": "1.0",
                "effective_date": "2026-01-01",
                "status": "active",
            }
        ]
        indexed = copilot.load_and_index_sections(test_sections)
        self.assertGreater(indexed, 0)

        mock_store = MagicMock()
        mock_store.store_chunks.return_value = indexed

        res = copilot.sync_to_supabase(store=mock_store)
        self.assertEqual(res, indexed)
        mock_store.store_chunks.assert_called_once()
        args, kwargs = mock_store.store_chunks.call_args
        chunks_passed = kwargs.get("chunks") if "chunks" in kwargs else (args[0] if args else [])
        self.assertEqual(len(chunks_passed), indexed)


class TestSupabaseSimilaritySearch(unittest.TestCase):
    """Unit tests for SupabasePolicyStore.search_similar()."""

    def setUp(self) -> None:
        self.mock_client = MagicMock()
        self.mock_model = MockEmbeddingModel768(768)
        self.store = SupabasePolicyStore(
            client=self.mock_client,
            embedding_model=self.mock_model,
        )

    def test_invalid_top_k_raises_value_error(self) -> None:
        """top_k <= 0 or not an int raises ValueError."""
        with self.assertRaises(ValueError):
            self.store.search_similar(query="test", top_k=0)
        with self.assertRaises(ValueError):
            self.store.search_similar(query="test", top_k=-5)

    def test_missing_query_and_embedding_raises_value_error(self) -> None:
        """Omitting both query and query_embedding raises ValueError."""
        with self.assertRaises(ValueError):
            self.store.search_similar(query=None, query_embedding=None)
        with self.assertRaises(ValueError):
            self.store.search_similar(query="   ", query_embedding=None)

    def test_invalid_embedding_dimension_raises_value_error(self) -> None:
        """query_embedding with dimension != 768 raises ValueError."""
        bad_vec_384 = np.ones(384, dtype=np.float32)
        with self.assertRaises(ValueError):
            self.store.search_similar(query_embedding=bad_vec_384)

    def test_non_finite_embedding_raises_value_error(self) -> None:
        """query_embedding containing NaN or Inf raises ValueError."""
        bad_vec = np.ones(768, dtype=np.float32)
        bad_vec[10] = np.nan
        with self.assertRaises(ValueError):
            self.store.search_similar(query_embedding=bad_vec)

        bad_vec[10] = np.inf
        with self.assertRaises(ValueError):
            self.store.search_similar(query_embedding=bad_vec)

    def test_search_similar_with_text_query_calls_rpc(self) -> None:
        """Text query is embedded via model and sent to Supabase RPC."""
        mock_rpc_builder = MagicMock()
        mock_rpc_builder.execute.return_value = MagicMock(
            data=[
                {
                    "id": "uuid-1",
                    "doc_id": "POL-SYN-001",
                    "document_title": "Synthetic Policy",
                    "section_heading": "1. Section",
                    "chunk_text": "Equipment allowance is $500.",
                    "version": "1.0",
                    "effective_date": "2026-01-01",
                    "status": "active",
                    "similarity": 0.885,
                }
            ]
        )
        self.mock_client.rpc.return_value = mock_rpc_builder

        results = self.store.search_similar(
            query="What is the equipment allowance?",
            top_k=3,
            filter_active_only=True,
            filter_doc_id="POL-SYN-001",
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["doc_id"], "POL-SYN-001")
        self.assertEqual(results[0]["similarity"], 0.885)

        self.mock_client.rpc.assert_called_once()
        rpc_name, rpc_params = self.mock_client.rpc.call_args[0]
        self.assertEqual(rpc_name, "match_policy_chunks")
        self.assertEqual(len(rpc_params["query_embedding"]), 768)
        self.assertEqual(rpc_params["match_count"], 3)
        self.assertTrue(rpc_params["filter_active_only"])
        self.assertEqual(rpc_params["filter_doc_id"], "POL-SYN-001")

    def test_search_similar_with_precomputed_embedding(self) -> None:
        """Precomputed 768-dim embedding bypasses text embedding and invokes RPC."""
        mock_rpc_builder = MagicMock()
        mock_rpc_builder.execute.return_value = MagicMock(
            data=[
                {"doc_id": "POL-SYN-002", "similarity": 0.95},
                {"doc_id": "POL-SYN-001", "similarity": 0.72},
            ]
        )
        self.mock_client.rpc.return_value = mock_rpc_builder

        vec = np.ones(768, dtype=np.float32)
        results = self.store.search_similar(
            query_embedding=vec,
            top_k=5,
            filter_active_only=False,
        )

        self.assertEqual(len(results), 2)
        # Results are sorted descending by similarity
        self.assertEqual(results[0]["doc_id"], "POL-SYN-002")
        self.assertFalse(self.mock_client.rpc.call_args[0][1]["filter_active_only"])

    def test_missing_rpc_raises_runtime_error_with_instructions(self) -> None:
        """PGRST202 raises clear RuntimeError advising user to run SQL."""
        mock_rpc_builder = MagicMock()
        mock_rpc_builder.execute.side_effect = Exception("PGRST202: Could not find the function")
        self.mock_client.rpc.return_value = mock_rpc_builder

        with self.assertRaises(RuntimeError) as ctx:
            self.store.search_similar(query="test query")
        self.assertIn("docs/supabase_match_policy_chunks.sql", str(ctx.exception))

    def test_client_fallback_when_rpc_missing(self) -> None:
        """When fallback_to_client=True, computes cosine similarity over fetched chunks."""
        mock_rpc_builder = MagicMock()
        mock_rpc_builder.execute.side_effect = Exception("PGRST202: Could not find function")
        self.mock_client.rpc.return_value = mock_rpc_builder

        mock_query = MagicMock()
        mock_query.limit.return_value = mock_query

        # Stored vector 1 is close to query, stored vector 2 is orthogonal
        v1 = [1.0] + [0.0] * 767
        v2 = [0.0, 1.0] + [0.0] * 766
        mock_query.execute.return_value = MagicMock(
            data=[
                {"doc_id": "POL-1", "chunk_text": "Chunk 1", "status": "active", "embedding": v1},
                {"doc_id": "POL-2", "chunk_text": "Chunk 2", "status": "active", "embedding": v2},
            ]
        )
        mock_table = MagicMock()
        mock_table.select.return_value = mock_query
        mock_query.eq.return_value = mock_query
        self.mock_client.table.return_value = mock_table

        q_vec = np.zeros(768, dtype=np.float32)
        q_vec[0] = 1.0  # aligns with v1

        results = self.store.search_similar(
            query_embedding=q_vec,
            top_k=2,
            fallback_to_client=True,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["doc_id"], "POL-1")
        self.assertAlmostEqual(results[0]["similarity"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
