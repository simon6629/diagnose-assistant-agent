from app.agent.state import RetrievedChunk
from app.config import get_settings
from app.db.session import get_db_pool
from app.rag.embeddings import embed_query

HYBRID_RRF_SQL = """
WITH filtered AS (
    SELECT
        id,
        source_name,
        focus_entity,
        question_type,
        question,
        answer,
        embedding,
        tsv,
        1.0 - (embedding <=> %s::vector) AS cosine_sim
    FROM knowledge_chunks
    WHERE (%s::text IS NULL OR question_type = %s)
),
dense_rank AS (
    SELECT
        id,
        ROW_NUMBER() OVER (ORDER BY cosine_sim DESC) AS r_dense
    FROM filtered
    WHERE cosine_sim >= %s
    ORDER BY cosine_sim DESC
    LIMIT 30
),
bm25_rank AS (
    SELECT
        id,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC) AS r_bm25
    FROM filtered
    WHERE cosine_sim >= %s
      AND tsv @@ plainto_tsquery('english', %s)
    ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
    LIMIT 30
),
rrf AS (
    SELECT
        COALESCE(d.id, b.id) AS id,
        COALESCE(1.0 / (60 + d.r_dense), 0.0) + COALESCE(1.0 / (60 + b.r_bm25), 0.0) AS score
    FROM dense_rank d
    FULL OUTER JOIN bm25_rank b ON d.id = b.id
)
SELECT
    f.id::text,
    f.source_name,
    f.focus_entity,
    f.question_type,
    f.question,
    f.answer,
    r.score,
    f.cosine_sim
FROM rrf r
JOIN filtered f ON f.id = r.id
ORDER BY r.score DESC
LIMIT %s;
"""


async def hybrid_search(
    query: str,
    top_k: int | None = None,
    question_type: str | None = None,
    min_similarity: float | None = None,
) -> list[RetrievedChunk]:
    """Run Metadata pre-filtering + cosine similarity gate + BM25 + pgvector fused via RRF."""
    settings = get_settings()
    limit = top_k or settings.rag_top_k
    threshold = min_similarity if min_similarity is not None else settings.rag_min_similarity

    query_vec = await embed_query(query)
    vec_literal = "[" + ",".join(f"{v:.8f}" for v in query_vec) + "]"

    pool = await get_db_pool()
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                HYBRID_RRF_SQL,
                (
                    vec_literal,
                    question_type,
                    question_type,
                    threshold,
                    query,
                    threshold,
                    query,
                    query,
                    limit,
                ),
            )
            rows = await cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=row[0],
            source_name=row[1],
            focus_entity=row[2],
            question_type=row[3],
            question=row[4],
            answer=row[5],
            rrf_score=float(row[6]),
            cosine_similarity=float(row[7]),
        )
        for row in rows
    ]
