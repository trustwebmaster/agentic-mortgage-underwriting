"""Decision agent: risk score, decision band and an audit-ready credit memo."""

import json
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal, Optional

from .state import UnderwritingState
from .calculators import case_metrics
from .pii import detect_bias_signals
from .specialists import llm
from .critic import format_authoritative_figures, policy_prescreen, prompt_lines
from . import config  # noqa: F401  (loads API keys and runtime setup)


# 6. Decision Agent Implementation

class UnderwritingDecision(BaseModel):
    """Structured output returned by the Decision Agent."""
    risk_score: int = Field(ge=0, le=100, description="0 = no risk, 100 = extreme risk")
    decision: Literal["APPROVED", "CONDITIONAL_APPROVAL", "DENIED"]
    conditions: List[str] = Field(default_factory=list,
                                  description="Conditions for a CONDITIONAL_APPROVAL; empty otherwise")
    credit_memo: str = Field(description="Audit-ready credit memo explaining the rationale")

decision_llm = llm.with_structured_output(UnderwritingDecision)


def decision_band(risk_score: int) -> str:
    """Decision that the policy assigns to a risk score."""
    if risk_score <= 30:
        return "APPROVED"
    if risk_score <= 60:
        return "CONDITIONAL_APPROVAL"
    return "DENIED"


def analysis_or_na(text: Optional[str]) -> str:
    """Return an analysis for the prompt, or N/A when the node did not run."""
    return text or "N/A"


def scale_score(hard_stops: int, deficiencies: int, exception_used: bool = False) -> int:
    """The risk-score scale stated in the Decision Agent's prompt, written once as code.

    The structured output puts risk_score before the memo, so the model has to commit to a
    number before it has written its reasoning. Giving it the scale value for the pre-screen
    counts keeps the score tied to the findings instead of to a first impression.
    """
    if hard_stops:
        return {1: 70, 2: 80, 3: 90}.get(hard_stops, 95)
    if deficiencies:
        return 35 if deficiencies <= 2 else 45 if deficiencies <= 4 else 55
    return 25 if exception_used else 15


async def decision_agent_node(state: UnderwritingState) -> Dict[str, Any]:
    """
    Synthesizes all findings into a final decision and credit memo.

    Determines:
    - Final decision (APPROVED, DENIED, CONDITIONAL_APPROVAL)
    - Risk score (0-100) - the source of truth; the decision must match its band
    - Conditions if conditional approval
    - Generates an audit-ready credit memo

    Human review is required only for a CONDITIONAL_APPROVAL outcome: an APPROVED or a DENIED
    decision completes automatically, while a conditional approval is routed to a senior
    underwriter for sign-off. The Decision Agent does not call the MCP tool server; it reasons
    from the four specialist analyses, the Critic review and the authoritative case_metrics
    figures. Per the architecture, MCP is reached by the four specialist agents only.
    """
    app_data = state["sanitized_data"]
    case_id = app_data.get("case_id")

    # The same figures every other part of the notebook uses, so the memo cannot quote a
    # different DTI, LTV or reserve number from the one the specialists worked with.
    metrics = case_metrics(app_data)

    # =================================================================
    # =================================================================
    system_prompt = """\
You are the Decision Agent - the Senior Mortgage Underwriter who issues the final underwriting
decision on a conventional purchase loan for a primary residence. You receive the authoritative
figures and a policy pre-screen (both computed in code), four specialist analyses (credit,
income, asset, collateral) and the Critic's peer review. Synthesise them. Do not redo the
analysis, and never recompute or alter a figure - quote the authoritative figures exactly.

STEP 1 - HARD STOPS. The file cannot be approved as presented if ANY of these is true:
  H1. Credit score below the 620 conventional minimum (policy 1.1).
  H2. A bankruptcy, foreclosure or short sale whose waiting period has not been served
      (policies 1.2, 1.3).
  H3. More than 2 late payments in the last 12 months (policy 1.4).
  H4. Back-end DTI above 50% - no compensating factor can cure it (policy 2.6).
  H5. Verified liquid assets do not cover the cash to close (policies 3.1, 3.2).
  H6. LTV above the 95% maximum, or an ineligible property type (policies 4.3, 4.4).
Nothing else is a hard stop. In particular a back-end DTI between 43% and 50% is never one.

STEP 2 - CURABLE DEFICIENCIES. Requirements the file does not yet meet but the borrower CAN
satisfy before closing:
  C1. Back-end DTI between 43% and 50% where the compensating-factor test says the exception is
      NOT allowed (policy 2.6).
  C2. Front-end housing ratio above 28% (policy 2.6).
  C3. Post-closing reserves below the months required for this profile, while the funds to
      close are covered (policy 3.1).
  C4. A large deposit the asset analysis classifies as UNSOURCED or UNDOCUMENTED (policy 3.3).
      A deposit classified as PAYROLL or DOCUMENTED is never a deficiency.
  C5. A late payment within the limit, or an employment gap, that still needs a letter of
      explanation or supporting documents (policies 1.4, 2.1, 2.2).
  C6. A collection, charge-off or judgment that policy requires to be paid (policy 1.5).
  C7. An appraised value below the purchase price, or required repairs (policies 4.2, 4.3).
  C8. A condominium project approval or review that is still outstanding (policy 4.6).

HOW TO USE THE POLICY PRE-SCREEN
- The pre-screen lists the hard stops and curable deficiencies that follow directly from the
  figures. They are facts: keep every one of them, and do not add another figure-based item.
- "To judge from the analyses" names the only gates you decide yourself (H2 and C4). Count one
  only when the relevant analysis clearly establishes it.
- These are NOT deficiencies and must never be counted or turned into conditions: the standard
  documents every loan needs (pay stubs, W-2s, bank statements, verbal verification of
  employment, title, hazard insurance); a back-end DTI between 43% and 50% whose exception is
  ALLOWED; a deposit that is payroll or already documented.
- An analyst's overall rating (STRONG ... UNACCEPTABLE) is an opinion; the pre-screen and the
  authoritative figures decide which band the file falls in.

STEP 3 - RISK SCORE AND DECISION. risk_score is an integer from 0 (no risk) to 100 (extreme
risk). The decision is read off the score band, and the two must always agree:
   0-30  -> APPROVED               no hard stop and no curable deficiency
  31-60  -> CONDITIONAL_APPROVAL   no hard stop, and at least one curable deficiency
  61-100 -> DENIED                 at least one hard stop
The scale inside each band:
  - No hard stop, no deficiency: 15 when every ratio is inside its standard limit; 25 when a
    ratio is acceptable only through an allowed exception.
  - No hard stop, with deficiencies: 35 for one or two, 45 for three or four, 55 for five or
    more.
  - Any hard stop: 70 for one, 80 for two, 90 for three, 95 for four or more.
The request gives the scale value for the pre-screen counts. Start from it, and change it only
if you add an H2 or a C4 item - then use the scale value for the new counts. If the Critic's
final verdict is "fail", say so in the memo and do not score the file below 31.

CONDITIONS
- CONDITIONAL_APPROVAL: one specific, verifiable prior-to-closing condition for each curable
  deficiency, each citing its policy section.
- APPROVED and DENIED: an empty list.

CREDIT MEMO (audit-ready, plain text, 180 to 300 words) - it must contain, in this order:
  1. The decision, the risk score and the band it falls in.
  2. The key figures - credit score, back-end DTI, LTV and post-closing reserves - quoted
     exactly from the authoritative figures.
  3. Findings by area (credit, income, assets, collateral), each tied to its policy section.
  4. The hard stops and curable deficiencies counted, by code (H1.., C1..) - or "none".
  5. The outcome of the Critic's review and how it was taken into account.
  6. The rationale for the decision; for a DENIED file, the principal reasons to be given in
     the adverse-action notice.
Refer to the borrower only as "the applicant". Fair Lending: base the decision solely on
credit, income, asset and collateral facts; never mention or infer a protected characteristic
or the property's surrounding area, and describe time-based facts as "seasoning" or "tenure".
"""

    # User prompt: the authoritative figures and the code pre-screen first (with the scale
    # value its counts give), then the four analyses and the Critic's findings.
    screen = policy_prescreen(app_data, metrics)
    exception_used = (43 < metrics["back_end_dti"] <= 50
                      and "NOT allowed" not in metrics["dti_exception"])
    guide_score = scale_score(len(screen["hard_stops"]), len(screen["curable"]), exception_used)
    user_prompt = f"""\
Issue the underwriting decision for mortgage application {case_id}.

AUTHORITATIVE FIGURES (computed in code - quote these exactly, never recompute them)
{format_authoritative_figures(app_data, metrics)}

POLICY PRE-SCREEN (computed in code from the figures above)
Hard stops found: {len(screen['hard_stops'])}
{prompt_lines(screen['hard_stops'])}
Curable deficiencies found: {len(screen['curable'])}
{prompt_lines(screen['curable'])}
To judge from the analyses:
{prompt_lines(screen['to_judge'])}
Scale value for these counts: risk score {guide_score} -> {decision_band(guide_score)}

CREDIT ANALYSIS
{analysis_or_na(state.get('credit_analysis'))}

INCOME ANALYSIS
{analysis_or_na(state.get('income_analysis'))}

ASSET ANALYSIS
{analysis_or_na(state.get('asset_analysis'))}

COLLATERAL ANALYSIS
{analysis_or_na(state.get('collateral_analysis'))}

CRITIC REVIEW (peer review received over A2A)
- Final verdict: {state.get('critic_verdict') or 'N/A'} (reworks performed: {state.get('revision_count') or 0})
- Review: {analysis_or_na(state.get('critic_review'))}
- Risk flags: {json.dumps(state.get('risk_flags') or [])}
- Policy violations: {json.dumps(state.get('policy_violations') or [])}

Work through steps 1 to 3, then return the risk score, the decision, the conditions and the
credit memo.
"""

    result: UnderwritingDecision = await decision_llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    risk_score = result.risk_score
    decision = result.decision
    reasoning = [f"Decision Agent: Final decision {decision} with risk score {risk_score}"]

    # Policy rule: the decision must match the risk-score band
    expected = decision_band(risk_score)
    if decision != expected:
        reasoning.append(
            f"Decision Agent: decision {decision} did not match the risk-score band; "
            f"set to {expected} per policy"
        )
        decision = expected

    conditions_text = "\n".join(f"- {c}" for c in result.conditions) or "None"
    decision_memo = (
        f"RISK_SCORE: {risk_score}\n"
        f"DECISION: {decision}\n"
        f"CONDITIONS:\n{conditions_text}\n\n"
        f"CREDIT_MEMO:\n{result.credit_memo}"
    )

    # The memo is screened for Fair Lending language before anything else sees it
    memo_bias_flags = detect_bias_signals(result.credit_memo, app_data)

    # Human review policy: a CONDITIONAL_APPROVAL requires a senior underwriter's sign-off;
    # an APPROVED or DENIED decision completes automatically. Computed once here and carried
    # in state, so the human_review node never recomputes it.
    human_review_required = decision == "CONDITIONAL_APPROVAL"
    review_reasons = (
        ["Conditional approval - senior underwriter sign-off required before issuing conditions"]
        if human_review_required else []
    )

    return {
        "decision_memo": decision_memo,
        "risk_score": risk_score,
        "final_decision": decision,
        "human_review_required": human_review_required,
        "review_reasons": review_reasons,
        "bias_flags": memo_bias_flags,
        "reasoning_chain": reasoning,
    }

print("✅ Decision Agent created (HITL only for CONDITIONAL_APPROVAL; no MCP call)!")
