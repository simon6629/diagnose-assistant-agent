from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

WELCOME_MESSAGE = (
    "你好，我是健康症状参考助手（仅供健康信息参考，不能替代医生诊断）。\n"
    "如出现胸痛、呼吸困难、意识模糊、严重出血等紧急情况，请立即拨打澳洲急救电话 **000**。\n\n"
    "你可以直接描述你的不适；为了减少来回追问，建议尽量一次包含：\n"
    "1. **主要症状**（哪里不舒服）\n"
    "2. **持续时间**（如刚出现 / 2天 / 超过1周）\n"
    "3. **严重程度或伴随症状**（如轻/中/重，是否发烧、恶心、皮疹等）\n\n"
    "例如：*“我喉咙痛 3 天，低烧 37.8 度，吞咽有点疼，程度中等。”*"
)

QUICK_INTAKE_CHIPS = {
    "duration": ["今天刚出现 (<24h)", "1-3 天", "4-7 天", "超过 1 周"],
    "severity": ["轻微 (mild)", "中等 (moderate)", "较重 (severe)"],
}


class SymptomSlots(BaseModel):
    """Structured clinical intake slots inspired by OPQRST."""

    chief_complaint: str | None = Field(
        default=None, description="Primary symptom or discomfort reported by the user."
    )
    duration: str | None = Field(
        default=None, description="How long the symptom has lasted (e.g. '3 days', 'since morning')."
    )
    severity: Literal["mild", "moderate", "severe"] | None = Field(
        default=None, description="Overall severity level."
    )
    associated_symptoms: list[str] = Field(
        default_factory=list, description="Accompanying symptoms (e.g. fever, nausea, rash)."
    )
    red_flags_detected: list[str] = Field(
        default_factory=list, description="Any emergency red-flag symptoms detected."
    )
    age_group: str | None = Field(
        default=None, description="User age or age bracket if known."
    )
    allergies: list[str] = Field(
        default_factory=list, description="Known drug or food allergies."
    )
    existing_conditions: list[str] = Field(
        default_factory=list, description="Relevant chronic conditions or medical history."
    )
    current_medications: list[str] = Field(
        default_factory=list, description="Medications the user is currently taking."
    )

    def missing_required_slots(self) -> list[str]:
        """Deterministic sufficiency check for entering database retrieval."""
        missing: list[str] = []
        if not self.chief_complaint:
            missing.append("chief_complaint")
        if not self.duration:
            missing.append("duration")
        if not self.severity and not self.associated_symptoms:
            missing.append("severity_or_associated_symptoms")
        return missing

    def is_sufficient(self) -> bool:
        return len(self.missing_required_slots()) == 0


class RetrievedChunk(BaseModel):
    chunk_id: str
    source_name: str
    focus_entity: str | None = None
    question_type: str | None = None
    question: str
    answer: str
    rrf_score: float
    cosine_similarity: float = 0.0


class AgentState(TypedDict, total=False):
    user_id: str
    messages: Annotated[list[dict], add_messages]
    user_profile: dict[str, Any]
    pending_profile_update: dict[str, Any] | None
    slots: SymptomSlots
    clarification_count: int
    red_flags: list[str]
    search_query: str
    retrieved_chunks: list[RetrievedChunk]
    triage_outcome: Literal[
        "emergency_short_circuit",
        "awaiting_confirmation",
        "clarifying",
        "retrieved_advice",
        "incomplete_fallback",
    ]
    final_response: str
