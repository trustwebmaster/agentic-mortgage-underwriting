"""Assembles and compiles the underwriting graph with checkpointing, plus helpers to submit a human review."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command
from typing import Optional

from .state import UnderwritingState
from .specialists import (
    asset_analyst_node,
    collateral_analyst_node,
    credit_analyst_node,
    income_analyst_node,
    initialize_application,
)
from .critic_a2a import critic_a2a_node
from .decision import decision_agent_node
from .supervisor import (
    SPECIALIST_ORDER,
    check_human_review_required,
    route_from_supervisor,
    supervisor_node,
)
from .human_review import human_review_node, normalize_decision
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Build the Complete LangGraph Workflow

workflow = StateGraph(UnderwritingState)

# =================================================================
#
# Add all nodes, set the entry point, add fixed and conditional edges,
# and compile with a MemorySaver checkpointer.
# =================================================================
# --- Nodes -------------------------------------------------------------------------------
workflow.add_node("initialize", initialize_application)   # reset workflow fields, open audit trail
workflow.add_node("supervisor", supervisor_node)          # LLM planner + router + rework loop
workflow.add_node("credit", credit_analyst_node)          # specialists: MCP tools via bind_tools
workflow.add_node("income", income_analyst_node)
workflow.add_node("asset", asset_analyst_node)
workflow.add_node("collateral", collateral_analyst_node)
workflow.add_node("critic", critic_a2a_node)              # A2A client -> critic-analyst service
workflow.add_node("decision", decision_agent_node)        # risk score, decision, credit memo
workflow.add_node("human_review", human_review_node)      # interrupt() / Command(resume=...)

# --- Entry point and fixed edges ----------------------------------------------------------
workflow.set_entry_point("initialize")
workflow.add_edge("initialize", "supervisor")

# Every specialist, and the Critic, hands control back to the Supervisor. That return edge
# is what makes the rework loop possible: the Supervisor decides what runs next.
for worker in SPECIALIST_ORDER + ["critic"]:
    workflow.add_edge(worker, "supervisor")

# --- Conditional routing ------------------------------------------------------------------
# The Supervisor writes next_agent; route_from_supervisor reads it.
workflow.add_conditional_edges(
    "supervisor",
    route_from_supervisor,
    {
        "credit": "credit",
        "income": "income",
        "asset": "asset",
        "collateral": "collateral",
        "critic": "critic",
        "decision": "decision",
    },
)

# After the decision: pause for a human only on a CONDITIONAL_APPROVAL, otherwise finish.
workflow.add_conditional_edges(
    "decision",
    check_human_review_required,
    {"human_review": "human_review", "end": END},
)
workflow.add_edge("human_review", END)

# --- Compile ------------------------------------------------------------------------------
# The checkpointer is what lets interrupt() pause a run and Command(resume=...) continue it:
# state is saved per thread_id after every node.
memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)

print("✅ Workflow graph compiled successfully!")
print()
print("📊 Graph nodes:")
print("  initialize → supervisor (LLM planner, MAX_REVISIONS=3)")
print("  supervisor → credit | income | asset | collateral | critic | decision")
print("  credit | income | asset | collateral | critic → supervisor [rework loop]")
print("  decision → human_review (only if CONDITIONAL_APPROVAL) | END")
print("  human_review → END")
print()
print("🔌 Protocol layers:")
print("  MCP:  the four specialist agents call tools via tool_map (bind_tools)")
print("  A2A:  the supervisor's critic node calls the critic-analyst service (port 9105)")
print("  HITL: interrupt() / Command(resume=...) only for CONDITIONAL_APPROVAL cases")


# Render the compiled graph. LangGraph draws the Mermaid diagram of the workflow above.
# The PNG render reaches an external renderer, so fall back to the Mermaid source text
# (which always works offline) if that call cannot be made.
try:
    from IPython.display import Image, display
    display(Image(graph.get_graph().draw_mermaid_png()))
except Exception as exc:
    print("ℹ️ Could not render the PNG (external renderer unavailable):", exc)
    print("   Mermaid source of the compiled graph:\n")
    print(graph.get_graph().draw_mermaid())


# HITL Helper Functions - inspect a paused case and resume it

def get_pending_review(config: dict) -> Optional[dict]:
    """Return the interrupt payload if this thread is paused at human_review, else None."""
    snapshot = graph.get_state(config)
    if snapshot.next and "human_review" in snapshot.next and snapshot.interrupts:
        return snapshot.interrupts[0].value
    return None


async def resume_with_decision(config: dict, decision: str,
                               reviewer_id: str = "senior_underwriter", notes: str = "",
                               override_justification: str = "") -> dict:
    """
    Resume a paused workflow with the human reviewer's decision.

    1. Validates the decision, and the justification when it is an override
    2. Sends Command(resume=human_response) to the paused graph
    3. Returns the final state

    We use ainvoke because the graph contains async nodes (A2A + MCP).
    """
    pending = get_pending_review(config)
    if pending is None:
        raise RuntimeError("This case is not waiting for human review.")

    human_response = {
        "decision": normalize_decision(decision),
        "reviewer_id": reviewer_id,
        "notes": notes,
        "override_justification": override_justification,
    }

    # Checked here as well as in the node, so the reviewer gets the message before the
    # graph is resumed rather than as a failure part-way through.
    is_override = human_response["decision"] != pending.get("ai_decision")
    if is_override and not override_justification.strip():
        raise ValueError(
            f"⚠️ Your decision ({human_response['decision']}) overrides the AI recommendation "
            f"({pending.get('ai_decision')}). Provide an override justification - exceptions "
            "must be documented."
        )

    print("-" * 70)
    print("👤 HUMAN DECISION SUBMITTED")
    print("-" * 70)
    print(f"   Decision: {human_response['decision']}")
    print(f"   Reviewer: {reviewer_id}")
    print(f"   Notes: {notes}")
    if is_override:
        print(f"   ⚠️ OVERRIDE of AI recommendation ({pending.get('ai_decision')})")
        print(f"   Justification: {override_justification}")
    print("-" * 70)

    # Resume the paused graph
    return await graph.ainvoke(Command(resume=human_response), config)


async def submit_human_review(case_label: str, config: dict, decision: str,
                              reviewer_id: str, notes: str,
                              override_justification: str = "") -> None:
    """Show the paused case to the reviewer, then resume the graph with their decision."""
    print()
    print("=" * 80)
    print(f"👤 HUMAN REVIEW SECTION - {case_label}")
    print("=" * 80)
    print()

    snapshot = graph.get_state(config)
    pending = get_pending_review(config)

    if snapshot.values.get("human_review_completed"):
        print(f"ℹ️ Review already submitted: {snapshot.values.get('human_decision')} "
              f"- re-run the test case cell to review again.")
        return
    if pending is None:
        print("✅ No human review required - the workflow completed automatically.")
        return

    print("⏸️  WORKFLOW PAUSED FOR HUMAN OVERSIGHT (graph state saved by the checkpointer)")
    print("-" * 70)
    print()
    print("📊 AI RECOMMENDATION:")
    print(f"  Decision: {pending['ai_decision']}")
    print(f"  Risk Score: {pending['risk_score']}/100")
    print(f"  Bias Flags: {len(pending['bias_flags'])}")
    for flag in pending["bias_flags"]:
        print(f"     ⚠️ {flag}")
    print()
    print("❓ WHY REVIEW IS REQUIRED:")
    for reason in pending["review_reasons"]:
        print(f"  • {reason}")
    print()
    print("📝 MEMO EXCERPT:")
    print(pending["decision_memo"].replace("**", ""))
    print()

    if not notes.strip():
        raise ValueError("⚠️ Please provide review notes explaining your decision!")

    # Resume the graph with the reviewer's decision
    result = await resume_with_decision(config, decision, reviewer_id, notes,
                                        override_justification)

    print()
    print("=" * 70)
    print("✅ REVIEW SUBMITTED - WORKFLOW RESUMED AND COMPLETED")
    print("=" * 70)
    print(f"AI Recommendation: {result['ai_decision']}")
    print(f"Final Decision:    {result['final_decision']}")
    if result.get("human_override"):
        print(f"Override:          YES - {result.get('override_justification')}")
    print()
    print("👉 Run the next cell to generate the AI-powered final report")


print("✅ HITL helper functions created!")
print("\nUsage:")
print("  review = get_pending_review(config)")
print("  result = await resume_with_decision(config, 'APPROVED', 'reviewer_id', 'notes')")
print("  await submit_human_review('TEST CASE 1', config, 'APPROVED', 'reviewer_id', 'notes',")
print("                            override_justification='required only when overriding the AI')")
