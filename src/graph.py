from langgraph.graph import StateGraph, END
from src.state import AgentState
from src.nodes import (
    check_llm,
    parse_instructions,
    generate_data,
    verify_types,
    create_structure,
    validate_output,
)


def _route_after_llm(state: dict) -> str:
    if state.get("status") == "llm_unavailable":
        return "failed"
    return "ok"


def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("check_llm", check_llm)
    workflow.add_node("parse_instructions", parse_instructions)
    workflow.add_node("generate_data", generate_data)
    workflow.add_node("verify_types", verify_types)
    workflow.add_node("create_structure", create_structure)
    workflow.add_node("validate_output", validate_output)

    workflow.set_entry_point("check_llm")

    workflow.add_conditional_edges(
        "check_llm",
        _route_after_llm,
        {"failed": END, "ok": "parse_instructions"},
    )

    workflow.add_edge("parse_instructions", "generate_data")
    workflow.add_edge("generate_data", "verify_types")
    workflow.add_edge("verify_types", "create_structure")
    workflow.add_edge("create_structure", "validate_output")
    workflow.add_edge("validate_output", END)

    return workflow.compile()
