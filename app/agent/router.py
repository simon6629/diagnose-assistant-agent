from typing import Literal

from app.agent.state import AgentState, SymptomSlots
from app.config import get_settings


def route_after_triage(state: AgentState) -> Literal["emergency_response", "load_profile"]:
    """Short-circuit immediately if any red-flag symptom was detected on this turn."""
    if state.get("red_flags"):
        return "emergency_response"
    return "load_profile"


def route_after_extraction(
    state: AgentState,
    max_turns: int | None = None,
) -> Literal[
    "emergency_response",
    "confirm_profile_update",
    "ask_clarification",
    "retrieve_knowledge",
]:
    """Deterministic router: emergency -> HITL profile write -> clarify vs. retrieve."""
    slots = state.get("slots") or SymptomSlots()
    if slots.red_flags_detected:
        return "emergency_response"

    if state.get("pending_profile_update"):
        return "confirm_profile_update"

    limit = max_turns if max_turns is not None else get_settings().max_clarification_turns
    clarification_count = state.get("clarification_count", 0)

    if slots.is_sufficient() or clarification_count >= limit:
        return "retrieve_knowledge"
    return "ask_clarification"


def route_after_profile_confirmation(
    state: AgentState,
    max_turns: int | None = None,
) -> Literal["ask_clarification", "retrieve_knowledge"]:
    """Continue normal triage routing after the user approves or declines a profile update."""
    slots = state.get("slots") or SymptomSlots()
    limit = max_turns if max_turns is not None else get_settings().max_clarification_turns
    clarification_count = state.get("clarification_count", 0)

    if slots.is_sufficient() or clarification_count >= limit:
        return "retrieve_knowledge"
    return "ask_clarification"
