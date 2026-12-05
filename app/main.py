import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.graph import build_diagnose_graph
from app.agent.state import QUICK_INTAKE_CHIPS, WELCOME_MESSAGE, SymptomSlots
from app.config import get_settings
from app.db.audit import record_symptom_session
from app.db.session import close_db_pool, init_db_pool
from app.mcp_server.health_tools import call_mcp_tool
from app.observability import setup_tracing

NODE_STATUS_LABELS: dict[str, str] = {
    "red_flag_check": "已完成红旗急症安全筛查",
    "load_profile": "已通过 MCP 读取个人健康档案",
    "emergency_response": "已触发高危急症紧急响应",
    "extract_slots": "已解析并合并症状结构化信息",
    "confirm_profile_update": "已处理健康档案更新确认",
    "ask_clarification": "正在生成精准追问以补全信息",
    "retrieve_knowledge": "已完成权威医学知识库混合检索",
    "generate_advice": "已生成健康参考建议",
}


class ChatRequest(BaseModel):
    thread_id: str = Field(..., description="Conversation thread ID for state persistence.")
    user_id: str = Field(default="anonymous")
    message: str = Field(..., min_length=1)
    prefill_duration: str | None = None
    prefill_severity: Literal["mild", "moderate", "severe"] | None = None


class ConfirmProfileRequest(BaseModel):
    thread_id: str = Field(..., description="Paused LangGraph thread ID awaiting HITL confirmation.")
    user_id: str = Field(default="anonymous")
    approved: bool = Field(..., description="True to save proposed profile updates via MCP, False to skip.")


class ChatResponse(BaseModel):
    thread_id: str
    triage_outcome: str
    clarification_count: int
    slots: SymptomSlots
    reply: str
    pending_confirmation: dict[str, Any] | None = None


def _build_input_state(req: ChatRequest) -> dict:
    input_state: dict = {
        "user_id": req.user_id,
        "messages": [{"role": "user", "content": req.message}],
    }
    if req.prefill_duration or req.prefill_severity:
        input_state["slots"] = SymptomSlots(
            duration=req.prefill_duration,
            severity=req.prefill_severity,
        )
    return input_state


def _extract_interrupt_payload(snapshot_or_result: Any) -> dict[str, Any] | None:
    """Extract HITL interrupt payload from either ainvoke() result dict or aget_state() snapshot."""
    if isinstance(snapshot_or_result, dict) and "__interrupt__" in snapshot_or_result:
        interrupts = snapshot_or_result["__interrupt__"]
        if interrupts:
            val = getattr(interrupts[0], "value", interrupts[0])
            return val if isinstance(val, dict) else {"prompt": str(val)}
    tasks = getattr(snapshot_or_result, "tasks", None) or []
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or []
        if interrupts:
            val = getattr(interrupts[0], "value", interrupts[0])
            return val if isinstance(val, dict) else {"prompt": str(val)}
    return None


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    setup_tracing(
        console_export=settings.otel_console_export,
        otlp_endpoint=settings.otel_exporter_otlp_endpoint,
    )
    await init_db_pool()
    async with AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer:
        await checkpointer.setup()
        app.state.graph = build_diagnose_graph(checkpointer=checkpointer)
        try:
            yield
        finally:
            await close_db_pool()


app = FastAPI(title="Diagnose Assistant Agent", version="0.3.0", lifespan=lifespan)


@app.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/session/welcome")
async def get_welcome_prompt() -> dict:
    """Proactive Guided Intake prompt shown before the user's first symptom message."""
    return {
        "welcome_message": WELCOME_MESSAGE,
        "quick_chips": QUICK_INTAKE_CHIPS,
    }


@app.get("/profile/{user_id}")
async def read_profile(user_id: str) -> dict:
    """Inspect a user's stored health profile through the FastMCP tool layer."""
    return await call_mcp_tool("get_user_profile", {"user_id": user_id})


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, background_tasks: BackgroundTasks) -> ChatResponse:
    config = {"configurable": {"thread_id": req.thread_id}}
    result = await app.state.graph.ainvoke(_build_input_state(req), config=config)

    pending = _extract_interrupt_payload(result)
    if pending:
        slots = result.get("slots") or SymptomSlots()
        return ChatResponse(
            thread_id=req.thread_id,
            triage_outcome="awaiting_confirmation",
            clarification_count=result.get("clarification_count", 0),
            slots=slots,
            reply=pending.get("prompt", "请确认是否保存新的健康档案信息。"),
            pending_confirmation=pending,
        )

    triage_outcome = result.get("triage_outcome", "clarifying")
    clarification_count = result.get("clarification_count", 0)
    slots = result.get("slots") or SymptomSlots()
    retrieved_chunks = result.get("retrieved_chunks") or []

    background_tasks.add_task(
        record_symptom_session,
        user_id=req.user_id,
        thread_id=req.thread_id,
        slots=slots,
        triage_outcome=triage_outcome,
        clarification_turns=clarification_count,
        retrieved_chunks=retrieved_chunks,
    )

    return ChatResponse(
        thread_id=req.thread_id,
        triage_outcome=triage_outcome,
        clarification_count=clarification_count,
        slots=slots,
        reply=result.get("final_response", ""),
    )


@app.post("/chat/confirm", response_model=ChatResponse)
async def confirm_profile_update(
    req: ConfirmProfileRequest,
    background_tasks: BackgroundTasks,
) -> ChatResponse:
    """Resume a paused HITL thread after the user approves or declines saving profile updates."""
    config = {"configurable": {"thread_id": req.thread_id}}
    result = await app.state.graph.ainvoke(
        Command(resume={"approved": req.approved}),
        config=config,
    )

    triage_outcome = result.get("triage_outcome", "clarifying")
    clarification_count = result.get("clarification_count", 0)
    slots = result.get("slots") or SymptomSlots()
    retrieved_chunks = result.get("retrieved_chunks") or []

    background_tasks.add_task(
        record_symptom_session,
        user_id=req.user_id,
        thread_id=req.thread_id,
        slots=slots,
        triage_outcome=triage_outcome,
        clarification_turns=clarification_count,
        retrieved_chunks=retrieved_chunks,
    )

    return ChatResponse(
        thread_id=req.thread_id,
        triage_outcome=triage_outcome,
        clarification_count=clarification_count,
        slots=slots,
        reply=result.get("final_response", ""),
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """SSE streaming endpoint emitting status updates, token deltas, HITL interrupts, and metadata."""
    config = {"configurable": {"thread_id": req.thread_id}}
    input_state = _build_input_state(req)

    async def event_generator() -> AsyncGenerator[str, None]:
        async for mode, chunk in app.state.graph.astream(
            input_state,
            config=config,
            stream_mode=["updates", "custom"],
        ):
            if mode == "custom" and isinstance(chunk, dict) and chunk.get("type") == "token":
                yield _format_sse("token", {"content": chunk.get("content", "")})
            elif mode == "updates" and isinstance(chunk, dict):
                for node_name in chunk:
                    if node_name == "__interrupt__":
                        continue
                    yield _format_sse(
                        "status",
                        {
                            "node": node_name,
                            "label": NODE_STATUS_LABELS.get(node_name, node_name),
                        },
                    )

        snapshot = await app.state.graph.aget_state(config)
        final_values = snapshot.values if snapshot else {}
        pending = _extract_interrupt_payload(snapshot)
        slots = final_values.get("slots") or SymptomSlots()

        if pending:
            yield _format_sse(
                "confirmation_required",
                {
                    "thread_id": req.thread_id,
                    "triage_outcome": "awaiting_confirmation",
                    "slots": slots.model_dump(),
                    "pending_confirmation": pending,
                },
            )
            return

        triage_outcome = final_values.get("triage_outcome", "clarifying")
        clarification_count = final_values.get("clarification_count", 0)
        retrieved_chunks = final_values.get("retrieved_chunks") or []

        await record_symptom_session(
            user_id=req.user_id,
            thread_id=req.thread_id,
            slots=slots,
            triage_outcome=triage_outcome,
            clarification_turns=clarification_count,
            retrieved_chunks=retrieved_chunks,
        )

        yield _format_sse(
            "done",
            {
                "thread_id": req.thread_id,
                "triage_outcome": triage_outcome,
                "clarification_count": clarification_count,
                "slots": slots.model_dump(),
                "citations": [
                    {
                        "index": i + 1,
                        "chunk_id": c.chunk_id,
                        "source_name": c.source_name,
                        "focus_entity": c.focus_entity,
                    }
                    for i, c in enumerate(retrieved_chunks)
                ],
            },
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
