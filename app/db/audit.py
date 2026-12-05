import logging
from collections.abc import Iterable

from psycopg.types.json import Jsonb

from app.agent.state import RetrievedChunk, SymptomSlots
from app.db.session import get_db_pool

logger = logging.getLogger(__name__)

TERMINAL_OUTCOMES = {
    "emergency_short_circuit",
    "retrieved_advice",
    "incomplete_fallback",
}

ENSURE_USER_SQL = """
INSERT INTO user_profiles (user_id)
VALUES (%s)
ON CONFLICT (user_id) DO NOTHING;
"""

INSERT_SESSION_SQL = """
INSERT INTO symptom_sessions (
    user_id,
    thread_id,
    intake_state,
    triage_outcome,
    clarification_turns,
    retrieved_chunk_ids
)
VALUES (%s, %s, %s, %s, %s, %s::uuid[]);
"""


async def record_symptom_session(
    *,
    user_id: str,
    thread_id: str,
    slots: SymptomSlots,
    triage_outcome: str,
    clarification_turns: int,
    retrieved_chunks: Iterable[RetrievedChunk] = (),
) -> bool:
    """Persist a terminal triage session to PostgreSQL for auditability and evals.

    Only writes on terminal outcomes (ignores intermediate 'clarifying' turns).
    Returns True if a row was inserted, False otherwise.
    """
    if triage_outcome not in TERMINAL_OUTCOMES:
        return False

    chunk_ids = [c.chunk_id for c in retrieved_chunks if getattr(c, "chunk_id", None)]

    try:
        pool = await get_db_pool()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(ENSURE_USER_SQL, (user_id,))
                await cur.execute(
                    INSERT_SESSION_SQL,
                    (
                        user_id,
                        thread_id,
                        Jsonb(slots.model_dump()),
                        triage_outcome,
                        clarification_turns,
                        chunk_ids,
                    ),
                )
            await conn.commit()
        return True
    except Exception:
        logger.exception(
            "Failed to persist audit record for thread_id=%s outcome=%s",
            thread_id,
            triage_outcome,
        )
        return False
