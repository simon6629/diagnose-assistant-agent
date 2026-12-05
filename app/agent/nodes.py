from typing import Any

from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from app.agent.guardrails import (
    append_compliance_disclaimer,
    detect_red_flags,
    format_emergency_response,
)
from app.agent.state import AgentState, SymptomSlots
from app.config import build_azure_openai_client, get_settings
from app.mcp_server.health_tools import build_profile_idempotency_key, call_mcp_tool
from app.observability import record_token_usage, trace_node
from app.rag.retriever import hybrid_search


def _emit_custom(payload: dict[str, Any]) -> None:
    """Emit a custom stream event when running inside LangGraph astream(stream_mode='custom')."""
    try:
        writer = get_stream_writer()
        writer(payload)
    except RuntimeError:
        return


def _latest_user_text(state: AgentState) -> str:
    messages = state.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content", ""))
        if getattr(msg, "type", None) == "human":
            return str(getattr(msg, "content", ""))
    return ""


def compute_profile_diff(
    existing_profile: dict[str, Any],
    slots: SymptomSlots,
) -> dict[str, Any] | None:
    """Detect newly mentioned durable health facts (allergies, chronic conditions, medications)."""
    existing_allergies = {x.strip().lower() for x in existing_profile.get("allergies", [])}
    existing_conditions = {x.strip().lower() for x in existing_profile.get("chronic_conditions", [])}
    existing_meds = {x.strip().lower() for x in existing_profile.get("current_medications", [])}

    new_allergies = [x.strip() for x in slots.allergies if x.strip() and x.strip().lower() not in existing_allergies]
    new_conditions = [
        x.strip() for x in slots.existing_conditions if x.strip() and x.strip().lower() not in existing_conditions
    ]
    new_meds = [
        x.strip() for x in slots.current_medications if x.strip() and x.strip().lower() not in existing_meds
    ]
    new_age = slots.age_group if slots.age_group and slots.age_group != existing_profile.get("age_group") else None

    if not (new_allergies or new_conditions or new_meds or new_age):
        return None

    return {
        "age_group": new_age,
        "allergies": new_allergies,
        "chronic_conditions": new_conditions,
        "current_medications": new_meds,
    }


async def red_flag_check_node(state: AgentState) -> AgentState:
    """Deterministic per-turn emergency guardrail."""
    async with trace_node("red_flag_check") as span:
        latest_text = _latest_user_text(state)
        hits = detect_red_flags(latest_text)
        span.set_attribute("triage.red_flag_count", len(hits))
        return {"red_flags": hits}


async def load_profile_node(state: AgentState) -> AgentState:
    """Read persistent user health profile via MCPServer and pre-fill SymptomSlots."""
    user_id = state.get("user_id") or "anonymous"
    async with trace_node("load_profile", {"user.id": user_id}) as span:
        profile = await call_mcp_tool("get_user_profile", {"user_id": user_id})
        span.set_attribute("mcp.tool", "get_user_profile")

        current_slots = state.get("slots") or SymptomSlots()
        merged_slots = current_slots.model_copy(
            update={
                "age_group": current_slots.age_group or profile.get("age_group"),
                "allergies": list(dict.fromkeys([*profile.get("allergies", []), *current_slots.allergies])),
                "existing_conditions": list(
                    dict.fromkeys([*profile.get("chronic_conditions", []), *current_slots.existing_conditions])
                ),
                "current_medications": list(
                    dict.fromkeys([*profile.get("current_medications", []), *current_slots.current_medications])
                ),
            }
        )
        return {"user_profile": profile, "slots": merged_slots}


async def emergency_response_node(state: AgentState) -> AgentState:
    """Short-circuit node for emergency red-flag symptoms."""
    async with trace_node("emergency_response") as span:
        flags = state.get("red_flags") or (
            state["slots"].red_flags_detected if state.get("slots") else ["unspecified_red_flag"]
        )
        span.set_attribute("triage.outcome", "emergency_short_circuit")
        reply = format_emergency_response(flags)
        _emit_custom({"type": "token", "content": reply})
        return {
            "triage_outcome": "emergency_short_circuit",
            "final_response": reply,
            "messages": [{"role": "assistant", "content": reply}],
        }


async def extract_slots_node(state: AgentState) -> AgentState:
    """Extract and merge structured SymptomSlots, then check for new durable profile facts."""
    settings = get_settings()
    async with trace_node("extract_slots", {"llm.deployment": settings.azure_openai_chat_deployment}) as span:
        client = build_azure_openai_client(settings)
        current_slots = state.get("slots") or SymptomSlots()
        latest_text = _latest_user_text(state)

        system_prompt = (
            "You are a clinical intake information extractor. Merge the user's latest message into "
            "the existing SymptomSlots JSON. Preserve previously filled fields unless corrected. "
            "Extract allergies, existing_conditions (chronic illnesses), and current_medications if "
            "explicitly mentioned by the user. Do NOT invent facts. If the user mentions any emergency "
            "red flag (chest pain, trouble breathing, stroke signs, severe bleeding, suicidal thoughts), "
            "add it to red_flags_detected."
        )
        user_prompt = (
            f"Existing slots:\n{current_slots.model_dump_json()}\n\n"
            f"Latest user message:\n{latest_text}"
        )

        completion = await client.beta.chat.completions.parse(
            model=settings.azure_openai_chat_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=SymptomSlots,
            temperature=0.0,
        )
        record_token_usage(span, completion.usage)
        parsed = completion.choices[0].message.parsed or current_slots

        user_id = state.get("user_id") or "anonymous"
        existing_profile = state.get("user_profile") or {}
        pending_update = (
            compute_profile_diff(existing_profile, parsed) if user_id != "anonymous" else None
        )
        span.set_attribute("slots.is_sufficient", parsed.is_sufficient())
        span.set_attribute("profile.update_proposed", pending_update is not None)
        return {"slots": parsed, "pending_profile_update": pending_update}


async def confirm_profile_update_node(state: AgentState) -> AgentState:
    """HITL gate: pause via LangGraph interrupt() before mutating user_profiles via MCPServer."""
    pending = state.get("pending_profile_update")
    if not pending:
        return {"pending_profile_update": None}

    user_id = state.get("user_id") or "anonymous"
    decision = interrupt(
        {
            "action": "upsert_user_profile",
            "user_id": user_id,
            "proposed_changes": pending,
            "prompt": "检测到你在对话中提到了新的个人健康档案信息（过敏史/慢病/常服药/年龄段），是否保存到你的长期健康档案？",
        }
    )

    approved = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    updated_profile = state.get("user_profile") or {}

    async with trace_node("confirm_profile_update", {"hitl.approved": approved}) as span:
        if approved:
            idem_key = build_profile_idempotency_key(user_id, pending)
            res = await call_mcp_tool(
                "upsert_user_profile",
                {
                    "user_id": user_id,
                    "idempotency_key": idem_key,
                    "age_group": pending.get("age_group"),
                    "allergies": pending.get("allergies", []),
                    "chronic_conditions": pending.get("chronic_conditions", []),
                    "current_medications": pending.get("current_medications", []),
                },
            )
            span.set_attribute("mcp.tool", "upsert_user_profile")
            updated_profile = res.get("profile", updated_profile)

    return {"user_profile": updated_profile, "pending_profile_update": None}


async def ask_clarification_node(state: AgentState) -> AgentState:
    """Stream 1-2 targeted, high-information-gain follow-up questions for missing slots."""
    settings = get_settings()
    async with trace_node("ask_clarification", {"llm.deployment": settings.azure_openai_chat_deployment}) as span:
        client = build_azure_openai_client(settings)
        slots = state.get("slots") or SymptomSlots()
        missing = slots.missing_required_slots()
        next_count = state.get("clarification_count", 0) + 1

        system_prompt = (
            "You are a helpful health intake assistant. Ask 1 to 2 concise, empathetic follow-up "
            "questions in the same language as the user to fill ONLY the missing slots listed. "
            "Never repeat questions already answered in existing slots or the user's health profile. "
            "Do not diagnose."
        )
        user_prompt = (
            f"Known slots (includes loaded health profile): {slots.model_dump_json()}\n"
            f"Missing required slots: {missing}\n"
            f"Latest user message: {_latest_user_text(state)}"
        )

        stream = await client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.3,
            stream=True,
            stream_options={"include_usage": True},
        )
        parts: list[str] = []
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                record_token_usage(span, chunk.usage)
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                parts.append(token)
                _emit_custom({"type": "token", "content": token})

        question = "".join(parts).strip() or "能补充一下症状持续了多久以及大致的严重程度吗？"
        if not parts:
            _emit_custom({"type": "token", "content": question})

        span.set_attribute("triage.outcome", "clarifying")
        span.set_attribute("triage.clarification_count", next_count)
        return {
            "clarification_count": next_count,
            "triage_outcome": "clarifying",
            "final_response": question,
            "messages": [{"role": "assistant", "content": question}],
        }


async def retrieve_knowledge_node(state: AgentState) -> AgentState:
    """Rewrite structured slots into an English clinical search query and run Hybrid RAG."""
    settings = get_settings()
    async with trace_node("retrieve_knowledge", {"llm.deployment": settings.azure_openai_chat_deployment}) as span:
        client = build_azure_openai_client(settings)
        slots = state.get("slots") or SymptomSlots()

        rewrite = await client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Convert the structured patient symptom slots into a concise English medical "
                        "search query (5-15 words) suitable for retrieving NIH MedQuAD symptom & "
                        "condition articles. Output ONLY the search query."
                    ),
                },
                {"role": "user", "content": slots.model_dump_json()},
            ],
            temperature=0.0,
        )
        record_token_usage(span, rewrite.usage)
        query = (rewrite.choices[0].message.content or slots.chief_complaint or "").strip()
        chunks = await hybrid_search(query=query)
        span.set_attribute("rag.retrieved_count", len(chunks))
        if chunks:
            span.set_attribute("rag.top_rrf_score", round(chunks[0].rrf_score, 6))
        return {"search_query": query, "retrieved_chunks": chunks}


async def generate_advice_node(state: AgentState) -> AgentState:
    """Stream strictly grounded health guidance (or honest abstention if no relevant chunks)."""
    settings = get_settings()
    async with trace_node("generate_advice", {"llm.deployment": settings.azure_openai_chat_deployment}) as span:
        slots = state.get("slots") or SymptomSlots()
        chunks = state.get("retrieved_chunks") or []
        is_complete = slots.is_sufficient()

        # Honest abstention guardrail: if similarity gate filtered out all chunks, never hallucinate
        if not chunks:
            abstention = append_compliance_disclaimer(
                "已收到你描述的症状信息，但当前医学知识库中未检索到与你症状直接匹配的高相关性参考指南。"
                "为保证信息严谨，我不会脱离权威来源自行推测病因或用药建议。\n\n"
                "建议直接预约全科医生（GP）进行面对面评估；如症状持续加重或出现呼吸困难、胸痛、高热不退等情况，请及时就医或拨打澳洲 000。"
            )
            _emit_custom({"type": "token", "content": abstention})
            span.set_attribute("triage.outcome", "incomplete_fallback")
            span.set_attribute("rag.abstained", True)
            return {
                "triage_outcome": "incomplete_fallback",
                "final_response": abstention,
                "messages": [{"role": "assistant", "content": abstention}],
            }

        client = build_azure_openai_client(settings)
        context_blocks = "\n\n".join(
            f"[{i + 1}] Source: {c.source_name} | Topic: {c.focus_entity or 'General'} "
            f"(sim={c.cosine_similarity:.2f})\nQ: {c.question}\nA: {c.answer}"
            for i, c in enumerate(chunks)
        )

        system_prompt = (
            "You are a strictly grounded health information assistant. Follow these hard rules:\n"
            "1. Use ONLY facts explicitly stated in the retrieved reference passages below. Do NOT "
            "add external medical claims, causes, treatments, or dosages not present in the passages.\n"
            "2. Summarize the user's symptoms briefly, then present non-diagnostic possible causes, "
            "self-care steps, and warning signs strictly from the retrieved passages, citing each "
            "claim inline as [1], [2], etc.\n"
            "3. If the user has known allergies/conditions in SymptomSlots and a passage mentions "
            "relevant precautions, highlight them clearly.\n"
            "4. If the passages only partially cover the user's symptoms, explicitly state what is "
            "not covered rather than guessing.\n"
            "5. Never give a definitive diagnosis or prescribe medication dosages.\n"
            "Respond in the same language as the user."
        )
        user_prompt = (
            f"Symptom slots: {slots.model_dump_json()}\n"
            f"Slots complete: {is_complete}\n\n"
            f"Retrieved medical references:\n{context_blocks}"
        )

        stream = await client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            stream=True,
            stream_options={"include_usage": True},
        )
        parts: list[str] = []
        async for chunk in stream:
            if getattr(chunk, "usage", None):
                record_token_usage(span, chunk.usage)
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content
                parts.append(token)
                _emit_custom({"type": "token", "content": token})

        raw_reply = "".join(parts)
        final_reply = append_compliance_disclaimer(raw_reply)
        if len(final_reply) > len(raw_reply):
            _emit_custom({"type": "token", "content": final_reply[len(raw_reply) :]})

        outcome = "retrieved_advice" if is_complete else "incomplete_fallback"
        span.set_attribute("triage.outcome", outcome)
        span.set_attribute("rag.abstained", False)
        return {
            "triage_outcome": outcome,
            "final_response": final_reply,
            "messages": [{"role": "assistant", "content": final_reply}],
        }
