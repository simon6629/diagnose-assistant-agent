"""Standard MCP 2.x Server exposing ACL-scoped user health profile and history tools.

Can be invoked in-process via `call_mcp_tool(...)` or run standalone over stdio:
    uv run python -m app.mcp_server.health_tools
"""

import hashlib
import json
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from app.db.session import get_db_pool

mcp = MCPServer("diagnose-assistant-health-tools")


class UserProfileData(BaseModel):
    user_id: str
    age_group: str | None = None
    sex: str | None = None
    allergies: list[str] = Field(default_factory=list)
    chronic_conditions: list[str] = Field(default_factory=list)
    current_medications: list[str] = Field(default_factory=list)


class ProfileUpdateInput(BaseModel):
    user_id: str = Field(..., min_length=1)
    age_group: str | None = None
    sex: str | None = None
    allergies: list[str] = Field(default_factory=list)
    chronic_conditions: list[str] = Field(default_factory=list)
    current_medications: list[str] = Field(default_factory=list)
    idempotency_key: str = Field(..., min_length=8)


def build_profile_idempotency_key(user_id: str, update_payload: dict[str, Any]) -> str:
    """Deterministically generate an idempotency key in wrapper code (never by LLM)."""
    canonical = json.dumps({"user_id": user_id, "update": update_payload}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


@mcp.tool()
async def get_user_profile(user_id: str) -> dict[str, Any]:
    """Read persistent allergies, chronic conditions, and medications for a specific user."""
    if not user_id or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")

    pool = await get_db_pool()
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT user_id, age_group, sex, allergies, chronic_conditions, current_medications
                FROM user_profiles
                WHERE user_id = %s
                """,
                (user_id,),
            )
            row = await cur.fetchone()

    if not row:
        return UserProfileData(user_id=user_id).model_dump()

    return UserProfileData(
        user_id=row[0],
        age_group=row[1],
        sex=row[2],
        allergies=list(row[3] or []),
        chronic_conditions=list(row[4] or []),
        current_medications=list(row[5] or []),
    ).model_dump()


@mcp.tool()
async def upsert_user_profile(
    user_id: str,
    idempotency_key: str,
    age_group: str | None = None,
    sex: str | None = None,
    allergies: list[str] | None = None,
    chronic_conditions: list[str] | None = None,
    current_medications: list[str] | None = None,
) -> dict[str, Any]:
    """Safely merge and persist user health profile fields (array-union, non-destructive)."""
    validated = ProfileUpdateInput(
        user_id=user_id,
        age_group=age_group,
        sex=sex,
        allergies=allergies or [],
        chronic_conditions=chronic_conditions or [],
        current_medications=current_medications or [],
        idempotency_key=idempotency_key,
    )

    pool = await get_db_pool()
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO user_profiles (
                    user_id, age_group, sex, allergies, chronic_conditions, current_medications, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, now())
                ON CONFLICT (user_id) DO UPDATE SET
                    age_group = COALESCE(EXCLUDED.age_group, user_profiles.age_group),
                    sex = COALESCE(EXCLUDED.sex, user_profiles.sex),
                    allergies = ARRAY(
                        SELECT DISTINCT x FROM unnest(
                            COALESCE(user_profiles.allergies, '{}') || COALESCE(EXCLUDED.allergies, '{}')
                        ) AS x
                    ),
                    chronic_conditions = ARRAY(
                        SELECT DISTINCT x FROM unnest(
                            COALESCE(user_profiles.chronic_conditions, '{}') || COALESCE(EXCLUDED.chronic_conditions, '{}')
                        ) AS x
                    ),
                    current_medications = ARRAY(
                        SELECT DISTINCT x FROM unnest(
                            COALESCE(user_profiles.current_medications, '{}') || COALESCE(EXCLUDED.current_medications, '{}')
                        ) AS x
                    ),
                    updated_at = now()
                RETURNING user_id, age_group, sex, allergies, chronic_conditions, current_medications;
                """,
                (
                    validated.user_id,
                    validated.age_group,
                    validated.sex,
                    validated.allergies,
                    validated.chronic_conditions,
                    validated.current_medications,
                ),
            )
            row = await cur.fetchone()
        await conn.commit()

    return {
        "status": "saved",
        "idempotency_key": validated.idempotency_key,
        "profile": UserProfileData(
            user_id=row[0],
            age_group=row[1],
            sex=row[2],
            allergies=list(row[3] or []),
            chronic_conditions=list(row[4] or []),
            current_medications=list(row[5] or []),
        ).model_dump(),
    }


@mcp.tool()
async def get_recent_sessions(user_id: str, limit: int = 3) -> list[dict[str, Any]]:
    """Fetch recent symptom triage session summaries for longitudinal context."""
    safe_limit = max(1, min(limit, 10))
    pool = await get_db_pool()
    async with pool.connection() as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT session_id::text, thread_id, triage_outcome, intake_state, created_at
                FROM symptom_sessions
                WHERE user_id = %s
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (user_id, safe_limit),
            )
            rows = await cur.fetchall()

    return [
        {
            "session_id": r[0],
            "thread_id": r[1],
            "triage_outcome": r[2],
            "intake_state": r[3],
            "created_at": r[4].isoformat() if r[4] else None,
        }
        for r in rows
    ]


async def call_mcp_tool(tool_name: str, arguments: dict[str, Any]) -> Any:
    """Invoke a registered MCPServer tool through the MCP 2.x tool dispatcher."""
    result = await mcp.call_tool(tool_name, arguments)
    if getattr(result, "structured_content", None) is not None:
        return result.structured_content
    blocks = getattr(result, "content", result)
    if isinstance(blocks, list) and blocks and hasattr(blocks[0], "text"):
        return json.loads(blocks[0].text)
    return result


if __name__ == "__main__":
    mcp.run()
