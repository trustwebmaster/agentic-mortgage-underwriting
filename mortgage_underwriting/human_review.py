"""Native human-in-the-loop review via LangGraph interrupt() for conditional approvals."""

from langgraph.types import interrupt
from typing import Any, Dict, Optional

from .state import UnderwritingState
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Human Review Node - Native HITL with interrupt()

VALID_DECISIONS = {"APPROVED", "CONDITIONAL_APPROVAL", "DENIED"}
DECISION_ALIASES = {"CONDITIONAL": "CONDITIONAL_APPROVAL", "REJECTED": "DENIED"}


def normalize_decision(decision: str) -> str:
    """Map reviewer input to the decision vocabulary used in the state."""
    d = (decision or "").strip().upper().replace(" ", "_")
    d = DECISION_ALIASES.get(d, d)
    if d not in VALID_DECISIONS:
        raise ValueError(f"Decision must be one of {sorted(VALID_DECISIONS)}, got '{decision}'")
    return d


def review_response_problem(response: Any, ai_decision: Optional[str]) -> Optional[str]:
    """Why a reviewer's response cannot be accepted - or None when it is valid.

    Pure and side-effect free, so the review node can call it on every re-execution.
    """
    if not isinstance(response, dict):
        return ("The review must be a dict with decision, reviewer_id, notes and "
                "override_justification.")
    try:
        decision = normalize_decision(response.get("decision", ""))
    except ValueError as exc:
        return str(exc)
    if decision != ai_decision and not (response.get("override_justification") or "").strip():
        return (f"Decision {decision} overrides the AI recommendation {ai_decision}: an "
                "override_justification is required - exceptions must be documented.")
    return None


def human_review_node(state: UnderwritingState) -> Dict[str, Any]:
    """
    Human-in-the-loop checkpoint for a conditional approval awaiting senior sign-off.

    The interrupt() call:
    - Pauses graph execution
    - Saves state to the checkpointer (MemorySaver)
    - Returns review_request to the caller
    - Waits for Command(resume=human_response) to continue

    NOTE: on resume this node runs again from the top, so everything
    before interrupt() must be side-effect free (no LLM calls, no printing).
    """
    # The Decision Agent already recorded why this case needs review - reuse it rather than
    # recomputing the same conditions here, where the two copies could drift apart.
    review_reasons = state.get("review_reasons") or ["Flagged for senior underwriter review"]

    # =================================================================
    #
    # 1. Build review_request dict with the keys the helper cells expect.
    # 2. Call interrupt(review_request) to pause the graph.
    # =================================================================
    # 1. Everything the reviewer needs to decide, read straight from state (no LLM call and
    #    no printing here: on resume this node runs again from its first line).
    review_request = {
        "case_id": state.get("case_id"),
        "ai_decision": state.get("final_decision"),
        "risk_score": state.get("risk_score"),
        "review_reasons": review_reasons,
        "bias_flags": state.get("bias_flags", []),
        "policy_violations": state.get("policy_violations", []),
        "risk_flags": state.get("risk_flags", []),
        "decision_memo": state.get("decision_memo") or "",
        "instructions": ("Reply with decision (APPROVED / CONDITIONAL_APPROVAL / DENIED), "
                         "reviewer_id and notes. An override_justification is required if "
                         "your decision differs from the AI recommendation."),
    }

    # 2. Pause. The checkpointer saves the state; interrupt() returns only when the graph is
    #    resumed with Command(resume=human_response), and its return value is that response.
    human_response = interrupt(review_request)

    # 3. Governance gate. A response that cannot be accepted - an unknown decision, or an
    #    override with no justification - pauses the graph AGAIN with the reason attached.
    #    It does not raise: the resume value is stored with the checkpoint, so an exception
    #    here would be replayed on every later resume and the case could never be completed.
    problem = review_response_problem(human_response, state.get("final_decision"))
    while problem:
        human_response = interrupt({**review_request, "error": problem})
        problem = review_response_problem(human_response, state.get("final_decision"))

    # RESUMED - the human's decision now gates the outcome
    ai_decision = state.get("final_decision")
    decision = normalize_decision(human_response.get("decision", ""))
    reviewer_id = human_response.get("reviewer_id", "unknown_reviewer")
    notes = human_response.get("notes", "No notes provided")
    justification = (human_response.get("override_justification") or "").strip()

    # =================================================================
    #
    # 1. Detect overrides (decision != ai_decision).
    # 2. Require justification for overrides.
    # 3. Return the state dict with the keys downstream cells expect.
    # =================================================================
    # 1. An override is any reviewer decision that departs from the AI recommendation.
    human_override = decision != ai_decision

    # 2. Exceptions must be documented. The gate above already sent an undocumented override
    #    back to the reviewer, so this is a last line of defence that should never fire.
    if human_override and not justification:
        raise ValueError(
            f"Reviewer decision {decision} overrides the AI recommendation {ai_decision}. "
            "An override_justification is required - exceptions must be documented."
        )

    reasoning = [f"Human Review: {reviewer_id} decided {decision} "
                 f"(AI recommended {ai_decision}) - notes: {notes}"]
    if human_override:
        reasoning.append(f"Human Review: OVERRIDE of the AI recommendation {ai_decision} -> "
                         f"{decision}; justification: {justification}")
    else:
        reasoning.append("Human Review: reviewer agreed with the AI recommendation - "
                         "no exception recorded")

    # 3. The reviewer's decision becomes final. The AI recommendation is preserved for the
    #    audit trail and for evaluation, and the case no longer reports as pending.
    return {
        "ai_decision": ai_decision,
        "human_decision": decision,
        "final_decision": decision,
        "human_notes": f"[{reviewer_id}] {notes}",
        "human_review_completed": True,
        "human_review_required": False,
        "human_override": human_override,
        "override_justification": justification if human_override else None,
        "reasoning_chain": reasoning,
    }


print("✅ Human review node created!")
print("  • Pauses with interrupt() when human review is required")
print("  • Resumes with Command(resume={'decision', 'reviewer_id', 'notes', 'override_justification'})")
print("  • Requires a documented justification whenever the reviewer overrides the AI")
