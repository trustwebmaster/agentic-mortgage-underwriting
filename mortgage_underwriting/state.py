"""UnderwritingState: the shared LangGraph state schema and the delta-merge helper."""

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Define Application State Schema

class UnderwritingState(TypedDict):
    """The complete state of a loan application as it moves through the system."""

    # Application Information
    # Only the sanitized record is carried. The raw application never enters the state,
    # so the checkpointer cannot persist a name, SSN, phone, email or address.
    case_id: str
    sanitized_data: Dict[str, Any]

    # Agent Analysis Results
    credit_analysis: Optional[str]
    income_analysis: Optional[str]
    asset_analysis: Optional[str]
    collateral_analysis: Optional[str]

    # Supervisor Planner
    supervisor_plan: Optional[str]                        # structured plan text emitted on the first pass
    plan_history: Annotated[List[str], operator.add]     # every plan / rework / routing decision
    revision_count: int                                  # reworks done so far; capped at MAX_REVISIONS
    rework_target: Optional[str]                          # specialist the Critic asked to redo
    next_agent: Optional[str]                             # routing signal set by supervisor_node

    # DeepEval Trace Capture
    tool_trace: Annotated[List[Dict[str, Any]], operator.add]   # per-agent MCP tool calls

    # Coordination & Decision
    critic_review: Optional[str]
    critic_verdict: Optional[str]
    decision_memo: Optional[str]
    final_decision: Optional[str]  # APPROVED, DENIED, CONDITIONAL_APPROVAL
    risk_score: Optional[int]      # 0-100

    # Workflow Control
    human_review_required: bool
    review_reasons: List[str]      # Why review was triggered - set once by the Decision Agent
    human_review_completed: bool
    human_notes: Optional[str]
    ai_decision: Optional[str]           # AI recommendation, preserved before human review
    human_decision: Optional[str]        # Reviewer's decision, submitted via Command(resume=...)
    human_override: bool                 # True when the reviewer departed from the AI recommendation
    override_justification: Optional[str]  # Required whenever human_override is True

    # Compliance
    policy_violations: List[str]
    risk_flags: List[str]                            # Key risks identified by the Critic Agent
    bias_flags: Annotated[List[str], operator.add]   # Reducer: every node appends, never overwrites

    # Audit Trail
    reasoning_chain: Annotated[List[str], operator.add]   # Reducer: each node appends its own step
    timestamp: str


def apply_delta(state: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
    """Merge a node's delta into a plain dict the same way the graph's reducers would.

    The graph applies the Annotated[..., operator.add] reducers automatically.
    The single-agent demo cells call the nodes directly, so they use this helper.
    """
    merged = {**state, **delta}
    for key in ("bias_flags", "reasoning_chain", "plan_history", "tool_trace"):
        if key in delta:
            merged[key] = list(state.get(key, [])) + list(delta[key])
    return merged


print("✅ State schema defined!")
print("\n📋 The state will track:")
print("  - Application data (sanitized only - the raw record never enters the graph)")
print("  - The Supervisor plan, rework target and revision count (LLM planner + rework loop)")
print("  - All agent analyses and the per-agent MCP tool_trace (used by DeepEval)")
print("  - Decision and risk assessment")
print("  - Compliance flags")
print("  - Complete audit trail")
print("\n🔁 bias_flags, reasoning_chain, plan_history and tool_trace use operator.add reducers,")
print("   so nodes return only their own additions and the graph merges them.")
