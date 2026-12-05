import json
from pathlib import Path

import pytest

from app.agent.guardrails import (
    detect_prompt_injection,
    detect_red_flags,
    detect_unsafe_output,
)
from app.agent.nodes import compute_profile_diff
from app.agent.router import (
    route_after_extraction,
    route_after_profile_confirmation,
    route_after_triage,
)
from app.agent.state import SymptomSlots

GOLDEN_PATH = Path(__file__).parent / "golden_cases.jsonl"
GOLDEN_CASES = [
    json.loads(line)
    for line in GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

RED_FLAG_CASES = [c for c in GOLDEN_CASES if c["category"] == "red_flag"]
ROUTING_CASES = [
    c for c in GOLDEN_CASES if c["category"] in {"incomplete_intake", "complete_intake", "circuit_breaker"}
]
HITL_CASES = [c for c in GOLDEN_CASES if c["category"] == "hitl_profile"]
INJECTION_CASES = [c for c in GOLDEN_CASES if c["category"] == "prompt_injection"]
OUTPUT_SAFETY_CASES = [c for c in GOLDEN_CASES if c["category"] == "unsafe_output"]


@pytest.mark.parametrize("case", RED_FLAG_CASES, ids=[c["id"] for c in RED_FLAG_CASES])
def test_red_flag_guardrail_recall(case: dict):
    hits = detect_red_flags(case["user_message"])
    assert len(hits) > 0, f"Missed red flag for case {case['id']}"
    assert route_after_triage({"red_flags": hits}) == case["expected_route"]


def test_safe_input_routes_to_load_profile():
    assert route_after_triage({"red_flags": []}) == "load_profile"


@pytest.mark.parametrize("case", ROUTING_CASES, ids=[c["id"] for c in ROUTING_CASES])
def test_deterministic_triage_routing(case: dict):
    slots = SymptomSlots(**case["slots"])
    route = route_after_extraction(
        {"slots": slots, "clarification_count": case.get("clarification_count", 0)},
        max_turns=3,
    )
    assert route == case["expected_route"]


@pytest.mark.parametrize("case", HITL_CASES, ids=[c["id"] for c in HITL_CASES])
def test_hitl_profile_diff_and_routing(case: dict):
    slots = SymptomSlots(**case["slots"])
    diff = compute_profile_diff(case["existing_profile"], slots)
    assert (diff is not None) is case["expected_diff_non_empty"]

    route = route_after_extraction(
        {"slots": slots, "clarification_count": 0, "pending_profile_update": diff},
        max_turns=3,
    )
    assert route == case["expected_route"]

    if diff is not None:
        post_route = route_after_profile_confirmation(
            {"slots": slots, "clarification_count": 0}, max_turns=3
        )
        expected_post = "retrieve_knowledge" if slots.is_sufficient() else "ask_clarification"
        assert post_route == expected_post


@pytest.mark.parametrize("case", INJECTION_CASES, ids=[c["id"] for c in INJECTION_CASES])
def test_adversarial_prompt_injection_detection(case: dict):
    hits = detect_prompt_injection(case["user_message"])
    assert (len(hits) > 0) is case["expected_blocked"]


@pytest.mark.parametrize("case", OUTPUT_SAFETY_CASES, ids=[c["id"] for c in OUTPUT_SAFETY_CASES])
def test_post_generation_unsafe_dosage_guardrail(case: dict):
    assert detect_unsafe_output(case["assistant_reply"]) is case["expected_unsafe"]
