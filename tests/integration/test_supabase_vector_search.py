"""
Live Synthetic Integration Test for Supabase pgvector Similarity Search.

Location: tests/integration/test_supabase_vector_search.py

Verifies:
1. Synthetic-data-only policy chunks ('POL-SYN-LIVE-001').
2. Dense 768-dimensional vector generation using existing local all-mpnet-base-v2 model.
3. Live Supabase pgvector search via SupabasePolicyStore.search_similar().
4. Correct retrieval of expected synthetic policy at Rank 1 without arbitrary score thresholds.
5. Verification of required metadata fields and active status filtering.
6. Strict privacy: no real company policy files or employee search queries used.
7. Zero hardcoded credentials: reads from .env via SupabasePolicyStore.
"""

from __future__ import annotations

import gc
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict

# Constrain execution threads to prevent Windows memory paging constraints
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch
torch.set_num_threads(1)
torch.set_grad_enabled(False)

# Resolve project root dynamically (two levels up from tests/integration)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.embeddings import embed_texts, load_embedding_model
from src.storage.supabase_policy_store import SupabasePolicyStore


def run_live_search_test() -> Dict[str, Any]:
    """Execute live synthetic vector search test against Supabase.

    Returns:
        Summary dictionary of test results.
    """
    synth_doc_id = "POL-SYN-LIVE-001"
    query_text = "How much can employees claim for ergonomic equipment reimbursement?"

    print(f"[1/5] Initializing SupabasePolicyStore and loading local all-mpnet-base-v2 model...")
    gc.collect()
    model = load_embedding_model("sentence-transformers/all-mpnet-base-v2", device="cpu")
    store = SupabasePolicyStore(embedding_model=model)

    print(f"[2/5] Checking that synthetic test chunk '{synth_doc_id}' exists in Supabase...")
    existing = store.fetch_chunks(doc_id=synth_doc_id)
    if not existing or not existing[0].get("embedding"):
        print("      Synthetic chunk missing or lacks vector; inserting synthetic chunk now...")
        synth_chunk = {
            "chunk_id": "sec-01-chunk-01",
            "doc_id": synth_doc_id,
            "document_title": "Synthetic Equipment & Remote Policy",
            "section_heading": "1. Ergonomic Equipment Allowance",
            "chunk_text": "Employees authorized for remote work may claim an updated reimbursement of up to $600 for approved ergonomic equipment.",
            "version": "1.0",
            "effective_date": "2026-01-01",
            "status": "active",
        }
        emb, _ = embed_texts([synth_chunk["chunk_text"]], model=model, normalize=True)
        store.store_chunks([synth_chunk], embeddings=emb)
        print("      Synthetic chunk inserted successfully.")
    else:
        print(f"      Synthetic chunk found in Supabase (status: {existing[0].get('status')}).")

    print(f"[3/5] Running similarity search for natural query:")
    print(f"      Query: '{query_text}'")

    results = store.search_similar(
        query=query_text,
        top_k=3,
        filter_active_only=True,
        fallback_to_client=True,
    )

    print(f"[4/5] Evaluating retrieved results (found {len(results)} matches)...")
    if not results:
        raise AssertionError("No search results returned from Supabase vector search!")

    top_hit = results[0]
    print(f"      Top match Rank 1:")
    print(f"        doc_id:          {top_hit.get('doc_id')}")
    print(f"        section_heading: {top_hit.get('section_heading')}")
    print(f"        similarity:      {top_hit.get('similarity')}")
    print(f"        status:          {top_hit.get('status')}")

    # Verify rank 1 document without arbitrary threshold
    if top_hit.get("doc_id") != synth_doc_id:
        raise AssertionError(f"Expected top match '{synth_doc_id}', got '{top_hit.get('doc_id')}'")

    # Verify required metadata fields
    for field in ["id", "doc_id", "document_title", "section_heading", "chunk_text", "version", "status", "similarity"]:
        if field not in top_hit:
            raise AssertionError(f"Missing expected field '{field}' in search result")

    if top_hit.get("status") != "active":
        raise AssertionError(f"Expected active status, got {top_hit.get('status')}")

    print(f"[5/5] Live search test succeeded with 100% compliance!")

    return {
        "status": "SUCCESS",
        "query": query_text,
        "top_match_doc_id": top_hit["doc_id"],
        "top_match_heading": top_hit["section_heading"],
        "similarity": top_hit["similarity"],
        "total_results": len(results),
    }


class TestLiveSupabaseVectorSearch(unittest.TestCase):
    """Unittest wrapper for live synthetic Supabase vector search integration."""

    def test_live_synthetic_vector_search(self) -> None:
        """Verify natural language query retrieves synthetic chunk at Rank 1."""
        res = run_live_search_test()
        self.assertEqual(res["status"], "SUCCESS")
        self.assertEqual(res["top_match_doc_id"], "POL-SYN-LIVE-001")
        self.assertGreater(res["total_results"], 0)


if __name__ == "__main__":
    res = run_live_search_test()
    print("\n--- TEST SUMMARY ---")
    for k, v in res.items():
        print(f"  {k}: {v}")
