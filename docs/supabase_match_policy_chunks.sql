-- =============================================================================
-- Enterprise Policy Copilot: pgvector Cosine Similarity Search Function
-- =============================================================================
--
-- Prerequisites:
-- 1. Table `public.policy_chunks` must exist with columns:
--    - id (uuid)
--    - doc_id (text)
--    - document_title (text)
--    - section_heading (text)
--    - chunk_text (text)
--    - version (text)
--    - effective_date (date)
--    - status (text)
--    - embedding (extensions.vector(768))
--    - created_at (timestamptz)
-- 2. The `vector` extension is pre-installed in the `extensions` schema.
--
-- Security & Permissions:
-- - Uses SECURITY INVOKER so queries execute with the caller's privileges.
-- - RPC execution is strictly restricted to `service_role` only.
-- - Public, anonymous (`anon`), and standard authenticated (`authenticated`) access is revoked.
-- - `service_role` is granted SELECT permission on `public.policy_chunks`.
--
-- Version Filtering Documentation:
-- - `filter_active_only` operates strictly on the `status` column (status = 'active').
-- - It excludes inactive, superseded, or archived policies.
-- - It does not independently perform multi-version date arithmetic or compare
--   effective dates across different document versions.
-- =============================================================================

-- Drop previous signature if updating
drop function if exists public.match_policy_chunks(extensions.vector, int, boolean, text);

create or replace function public.match_policy_chunks (
    query_embedding extensions.vector(768),
    match_count int default 5,
    filter_active_only boolean default true,
    filter_doc_id text default null
)
returns table (
    id uuid,
    doc_id text,
    document_title text,
    section_heading text,
    chunk_text text,
    version text,
    effective_date date,
    status text,
    similarity float
)
language plpgsql
security invoker
set search_path = public, extensions
as $$
begin
    -- Validate match_count parameter
    if match_count is null or match_count < 1 or match_count > 100 then
        raise exception 'match_count must be between 1 and 100';
    end if;

    return query
    select
        pc.id,
        pc.doc_id,
        pc.document_title,
        pc.section_heading,
        pc.chunk_text,
        pc.version,
        pc.effective_date,
        pc.status,
        round((1 - (pc.embedding <=> query_embedding))::numeric, 6)::float as similarity
    from public.policy_chunks pc
    where
        pc.embedding is not null
        -- filter_active_only filters the status column only (status = 'active')
        and (not filter_active_only or lower(trim(pc.status)) = 'active')
        and (filter_doc_id is null or pc.doc_id = filter_doc_id)
    order by
        pc.embedding <=> query_embedding
    limit match_count;
end;
$$;

-- Restrict RPC execution: revoke from public, anon, and authenticated; grant solely to service_role
revoke all on function public.match_policy_chunks(extensions.vector, int, boolean, text) from public, anon, authenticated;
grant execute on function public.match_policy_chunks(extensions.vector, int, boolean, text) to service_role;

-- Ensure service_role has SELECT permissions on public.policy_chunks
grant select on table public.policy_chunks to service_role;

-- Recommended HNSW index on the 768-dim embedding column for performant cosine similarity search
create index if not exists policy_chunks_embedding_hnsw_idx
on public.policy_chunks
using hnsw (embedding extensions.vector_cosine_ops);
