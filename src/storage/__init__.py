"""
Storage Module for Enterprise Policy Copilot.

Provides persistent cloud and vector storage adapters for enterprise policy chunks.
"""

from src.storage.supabase_policy_store import SupabasePolicyStore

__all__ = ["SupabasePolicyStore"]
