from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import (
    ask_clarification_node,
    confirm_profile_update_node,
    emergency_response_node,
    extract_slots_node,
    generate_advice_node,
    load_profile_node,
    red_flag_check_node,
    retrieve_knowledge_node,
)
from app.agent.router import (
    route_after_extraction,
    route_after_profile_confirmation,
    route_after_triage,
)
from app.agent.state import AgentState


def build_diagnose_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile the adaptive symptom-intake, MCP profile, HITL, and Hybrid RAG workflow."""
    builder = StateGraph(AgentState)

    builder.add_node("red_flag_check", red_flag_check_node)
    builder.add_node("load_profile", load_profile_node)
    builder.add_node("emergency_response", emergency_response_node)
    builder.add_node("extract_slots", extract_slots_node)
    builder.add_node("confirm_profile_update", confirm_profile_update_node)
    builder.add_node("ask_clarification", ask_clarification_node)
    builder.add_node("retrieve_knowledge", retrieve_knowledge_node)
    builder.add_node("generate_advice", generate_advice_node)

    builder.add_edge(START, "red_flag_check")
    builder.add_conditional_edges(
        "red_flag_check",
        route_after_triage,
        {
            "emergency_response": "emergency_response",
            "load_profile": "load_profile",
        },
    )
    builder.add_edge("load_profile", "extract_slots")
    builder.add_conditional_edges(
        "extract_slots",
        route_after_extraction,
        {
            "emergency_response": "emergency_response",
            "confirm_profile_update": "confirm_profile_update",
            "ask_clarification": "ask_clarification",
            "retrieve_knowledge": "retrieve_knowledge",
        },
    )
    builder.add_conditional_edges(
        "confirm_profile_update",
        route_after_profile_confirmation,
        {
            "ask_clarification": "ask_clarification",
            "retrieve_knowledge": "retrieve_knowledge",
        },
    )
    builder.add_edge("retrieve_knowledge", "generate_advice")
    builder.add_edge("emergency_response", END)
    builder.add_edge("ask_clarification", END)
    builder.add_edge("generate_advice", END)

    return builder.compile(checkpointer=checkpointer)
