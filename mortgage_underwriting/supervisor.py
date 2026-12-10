"""LLM supervisor/planner: orders the specialists, routes rework (max 3 revisions) and releases to the decision agent."""

import json
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from typing import Any, Dict, List

from .state import UnderwritingState
from .specialists import llm
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Supervisor (LLM Planner) + Routing Functions

MAX_REVISIONS = 3
SPECIALIST_ORDER = ["credit", "income", "asset", "collateral"]


class SupervisorPlan(BaseModel):
    """Structured plan the Supervisor emits on the first pass.
    Persisted to state so DeepEval can grade Plan Quality and Plan Adherence."""
    steps: List[str] = Field(
        description="Ordered list of analysis steps to underwrite this application")
    rationale: str = Field(
        description="Why this order, given this applicant's profile")


# Use with_structured_output on the main-thread client for the planning call.
_planner_llm = llm.with_structured_output(SupervisorPlan)

# =================================================================
# =================================================================
SUPERVISOR_PLANNER_PROMPT = """\
You are the Supervisor of a mortgage underwriting team - the planner. Before any analysis starts
you write the ordered plan the workflow will follow to underwrite ONE loan application, and you
explain why that plan suits this applicant.

THE TEAM AND THE FIXED ORDER OF WORK
Intake is already complete when you plan: the application has been PII-sanitized and the workflow
state initialised. From there the workflow engine runs these stages, always in this order:
1. Credit review - the Credit Analyst retrieves the credit policy (retrieve_policies) and checks
   the score against policy (check_credit_score_policy), then writes the credit analysis: score
   tier, payment history, derogatory events, collections.
2. Income review - the Income Analyst retrieves the income policy (retrieve_policies), totals the
   monthly obligations (calculate_total_debt_obligations), computes the back-end DTI
   (calculate_dti_ratio) and the housing ratio (calculate_housing_expense_ratio), then writes
   the income analysis.
3. Asset review - the Asset Analyst retrieves the asset policy (retrieve_policies), computes the
   post-closing reserves (calculate_reserves) and screens recent deposits
   (check_large_deposits), then writes the asset analysis.
4. Collateral review - the Collateral Analyst retrieves the property policy (retrieve_policies)
   and computes the LTV (calculate_ltv_ratio), then writes the collateral analysis: appraised
   value, LTV, condition and repairs, property type.
5. Peer review - the Critic, an independent A2A service, checks that the four analyses are
   complete and that their figures match the authoritative figures, and returns pass or fail.
   A pass releases the file to the Decision Agent. On a fail, the one analysis it names is
   redone with the Critic's feedback and reviewed again, at most 3 times; after the third
   rework the file moves on with the failure recorded and can no longer be approved outright.
6. Decision - the Decision Agent integrates the four analyses, the Critic's findings and the
   policy pre-screen into a risk score from 0 to 100 and reads the decision off it: a hard
   policy stop puts the file in 61-100 (DENIED), a curable deficiency in 31-60
   (CONDITIONAL_APPROVAL), a clean file in 0-30 (APPROVED). It lists the conditions and writes
   the credit memo.
7. Human sign-off - conditional: only when stage 6 returns CONDITIONAL_APPROVAL, the workflow
   pauses and a senior underwriter confirms or overrides the decision, giving a written
   justification for any override. For APPROVED or DENIED this stage is skipped and the
   workflow ends after stage 6.
Each analyst reads a different policy area, so the four policy retrievals are four different
look-ups: none is a repeat and none can be shared or skipped. A run without rework therefore
makes exactly 11 tool calls - 4 policy look-ups and 7 calculations or checks - and each supplies a
figure or a policy citation that the decision relies on.

HOW TO WRITE THE PLAN
- steps: exactly 7 strings, one per stage 1 to 7, in that order. Write each as ONE full sentence
  of 25 to 60 words in this form:
      Step N (<stage name>): the <agent> <its actions, each followed by its tool in brackets>,
      to establish <the question this stage must settle for THIS applicant>.
  For example, step 1 reads: "Step 1 (Credit review): the Credit Analyst retrieves the credit
  policy (retrieve_policies) and checks the score against it (check_credit_score_policy), to
  establish whether a score of <the applicant's score> meets the minimum and what the payment
  history adds." Name every tool of stages 1 to 4 (stages 5 to 7 use no tools). Write what each
  stage must settle as an open question ("whether ...", "what ...") built on a fact from the
  summary - never as a conclusion, because nothing has been analysed yet.
  Step 5 must state the pass/fail outcome and what a fail leads to (rework of the one named
  analysis, at most 3 times). Step 6 must state how the score maps to the three decisions.
  Step 7 must say who signs off and what they may do (a senior underwriter confirms or overrides
  the decision), and that it runs only after a CONDITIONAL_APPROVAL and is skipped otherwise. A
  bare label such as "Credit review" is not a step. Do not use arrows ("->") inside a step. Do
  not add, skip, merge or reorder stages, and do not plan any action the workflow above cannot
  perform.
- rationale: 4 or 5 sentences, in this order: why credit comes first and income second (credit
  decides basic eligibility; income sets the DTI on which the reserve requirement depends); why
  assets and collateral follow and nothing is decided before the peer review; which ONE stage
  carries the most risk for the profile in the summary, and why; and why every stage and tool
  call in the plan is necessary.
- Use only the facts in the applicant summary. Do not predict the decision and do not invent
  figures or thresholds.
"""


def _plan_summary(app: Dict[str, Any]) -> str:
    """Build a compact, PII-free applicant summary for the planner."""
    loan = app.get("loan", {})
    return json.dumps({
        "credit_score": app.get("credit_score"),
        "loan_amount": loan.get("amount"),
        "property_value": app.get("property", {}).get("appraised_value"),
        "employment_type": app.get("employment", {}).get("type"),
        "loan_purpose": loan.get("purpose", loan.get("use")),
    }, indent=2)


async def supervisor_node(state: UnderwritingState) -> Dict[str, Any]:
    """LLM Planner: builds a plan on the first pass, drives rework on subsequent passes.

    Pass 1 - LLM produces SupervisorPlan; route to the first specialist.
    Pass N - read the Critic verdict; rework one specialist or release to decision.
    All routing decisions are appended to plan_history for DeepEval Plan Adherence.
    """
    delta: Dict[str, Any] = {}
    revision = state.get("revision_count", 0)
    rework_target = state.get("rework_target")

    # User prompt: a compact, PII-free summary of the applicant and the ask for a plan.
    supervisor_user_prompt = f"""\
Create the underwriting plan for mortgage application {state.get('case_id')}.

APPLICANT SUMMARY (PII-free)
{_plan_summary(state['sanitized_data'])}

Return the 7 ordered steps (stages 1 to 7), each as one full sentence in the required form, and
the rationale for this applicant.
"""
    # -- Pass 1: build the plan ------------------------------------------------------------
    if not state.get("supervisor_plan"):
        plan: SupervisorPlan = await _planner_llm.ainvoke([
            SystemMessage(content=SUPERVISOR_PLANNER_PROMPT),
            HumanMessage(content=supervisor_user_prompt),
        ])
        plan_text = "STEPS: " + " -> ".join(plan.steps) + f"\nRATIONALE: {plan.rationale}"
        delta["supervisor_plan"] = plan_text
        delta["plan_history"] = [f"PLAN (pass 1): {plan_text}"]
        print(f"  ✓ Supervisor: plan created ({len(plan.steps)} steps)")

    # -- Rework: Critic flagged an issue and we still have budget --------------------------
    if rework_target and revision < MAX_REVISIONS:
        delta["next_agent"] = rework_target
        delta["revision_count"] = revision + 1
        delta["rework_target"] = None
        delta[f"{rework_target}_analysis"] = None   # clear so the specialist re-runs
        delta["critic_review"] = None               # force a fresh Critic pass
        delta["plan_history"] = delta.get("plan_history", []) + [
            f"REWORK #{revision + 1}: redo {rework_target} "
            f"(critic: {(state.get('critic_review') or '')[:80]})"
        ]
        print(f"  ✓ Supervisor: rework {rework_target} (revision {revision + 1}/{MAX_REVISIONS})")
        return delta

    # -- Route to next incomplete specialist ----------------------------------------------
    for name in SPECIALIST_ORDER:
        if state.get(f"{name}_analysis") is None:
            delta["next_agent"] = name
            delta["plan_history"] = delta.get("plan_history", []) + [f"ROUTE -> {name}"]
            print(f"  ✓ Supervisor: routing to {name}")
            return delta

    # -- All four done - send to Critic if not yet reviewed -------------------------------
    if not state.get("critic_review"):
        delta["next_agent"] = "critic"
        delta["plan_history"] = delta.get("plan_history", []) + ["ROUTE -> critic"]
        print("  ✓ Supervisor: all analyses done - routing to critic")
        return delta

    # -- Critic reviewed: rework cap hit or critic passed -> Decision ---------------------
    if rework_target and revision >= MAX_REVISIONS:
        delta["plan_history"] = delta.get("plan_history", []) + [
            f"MAX_REVISIONS ({MAX_REVISIONS}) reached - proceeding to decision"
        ]
        delta["rework_target"] = None
        print(f"  ✓ Supervisor: rework cap reached - routing to decision")

    delta["next_agent"] = "decision"
    delta["plan_history"] = delta.get("plan_history", []) + ["ROUTE -> decision"]
    print("  ✓ Supervisor: routing to decision")
    return delta


def route_from_supervisor(state: UnderwritingState) -> str:
    """Conditional edge: read next_agent set by supervisor_node."""
    return state.get("next_agent", "credit")


def check_human_review_required(state: UnderwritingState) -> str:
    """Conditional edge after the Decision Agent.

    Human review is required only for a CONDITIONAL_APPROVAL; APPROVED and DENIED end directly.
    """
    return "human_review" if state.get("human_review_required", False) else "end"


print("✅ Supervisor (LLM Planner) created - MAX_REVISIONS =", MAX_REVISIONS)
print("✅ route_from_supervisor and check_human_review_required ready")
print("   HITL rule: human_review only when final_decision == CONDITIONAL_APPROVAL")
