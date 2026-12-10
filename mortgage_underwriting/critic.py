"""Critic agent: policy pre-screen plus an LLM peer review of the four analyses."""

import asyncio
import os
import re
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Literal, Optional

from .state import UnderwritingState
from .calculators import case_metrics, rate_credit, rate_dti, rate_ltv
from .pii import detect_bias_signals
from . import config  # noqa: F401  (loads API keys and runtime setup)


# 5. Critic Agent Implementation

class CriticReview(BaseModel):
    """Structured output returned by the Critic Agent."""
    review: str = Field(
        description="Critical review and synthesis of the four specialist analyses")
    risk_flags: List[str] = Field(
        default_factory=list,
        description="Key risk factors, most important first")
    policy_violations: List[str] = Field(
        default_factory=list,
        description="Specific policy requirements the application fails to meet")
    verdict: Literal["pass", "fail"] = Field(
        description="pass = ready for decision; fail = one analysis needs rework")
    rework_target: Optional[str] = Field(
        default=None,
        description="When verdict is fail: exactly one of credit/income/asset/collateral. "
                    "Must be null when verdict is pass.")

# NOTE: Do NOT create a global critic_llm here.
# The A2A Critic server runs on a background thread with its own event loop.
# A structured-output wrapper bound to the main thread's ChatOpenAI would hang
# when called from the background loop.  Instead, critic_agent_node() creates
# a per-call wrapper via a dedicated ChatOpenAI + asyncio.to_thread().


# ---------------------------------------------------------------------------------------
# Code-side helpers shared by the Critic and the Decision Agent
# ---------------------------------------------------------------------------------------
# Three things about a file have one right answer, so they are worked out in Python and
# handed to the models as facts instead of being left to their judgement:
#   format_authoritative_figures - the headline figures, each beside its policy limit
#   policy_prescreen             - every policy gate that depends only on a figure
#   analysis_precheck            - whether each analysis exists and quotes the right figure

def format_authoritative_figures(app: Dict[str, Any], m: Dict[str, Any]) -> str:
    """The case_metrics() figures as prompt text, each beside the policy limit it is tested against."""
    score = app.get("credit_score", 0)

    def pct(value: float) -> str:
        """Rounded exactly as the MCP calculators round, so 49.41% here is 49.41% there."""
        return f"{round(value, 2)}%"

    if m["post_closing_liquid"] < 0:
        reserves = (f"NONE - liquid assets are ${abs(m['post_closing_liquid']):,.0f} SHORT of the "
                    "cash to close, so the borrower cannot fund closing (policies 3.1, 3.2)")
    else:
        reserves = (f"{m['reserve_months']:.1f} months of PITI after closing, against "
                    f"{m['required_reserve_months']} months required (policy 3.1)")
    reserve_basis = "; ".join(m["reserve_risk_reasons"]) or "standard profile"
    gap = m["appraisal_gap"]
    gap_text = (f"${abs(gap):,.0f} BELOW the purchase price" if gap < 0
                else f"${gap:,.0f} above the purchase price" if gap > 0
                else "equal to the purchase price")
    holdback_ceiling = min(5000.0, 0.03 * m["ltv_basis"])
    return "\n".join([
        f"- Credit score: {score} ({rate_credit(score)}; conventional minimum 620, policy 1.1)",
        f"- Qualifying monthly income: ${m['qualifying_income']:,.2f} (base ${m['base_income']:,.2f} "
        f"+ bonus ${m['bonus_income']:,.2f}). {m['income_note']}",
        f"- Existing monthly debts: ${m['existing_debt']:,.2f}; proposed housing payment (PITI): "
        f"${m['piti']:,.2f}",
        f"- Back-end DTI: {pct(m['back_end_dti'])} ({rate_dti(m['back_end_dti'])}; policy 2.6: 43% "
        "limit, up to 50% only with compensating factors)",
        f"- Compensating-factor test: {m['dti_exception']}",
        f"- Front-end housing ratio: {pct(m['front_end_ratio'])} (policy 2.6: 28% maximum)",
        f"- LTV: {pct(m['ltv'])} ({rate_ltv(m['ltv'])}) of ${m['ltv_basis']:,.0f}, the lower of price "
        "and appraisal (policy 4.3: 95% maximum, conventional primary residence)",
        f"- Appraised value: ${m['appraised_value']:,.0f}, {gap_text} of ${m['purchase_price']:,.0f}",
        f"- Cash to close: ${m['cash_to_close']:,.0f} (down payment ${m['down_payment']:,.0f} = "
        f"{m['down_payment_pct']:.1f}% of price, plus closing costs ${m['closing_costs']:,.0f}) "
        f"against verified liquid assets of ${m['liquid_assets']:,.0f}",
        f"- Post-closing reserves: {reserves}",
        f"- Reserve requirement basis: {reserve_basis}",
        f"- Required repairs: ${m['required_repairs']:,.0f} (policy 4.2 holdback escrow ceiling for "
        f"minor repairs: ${holdback_ceiling:,.0f})",
    ])


def policy_prescreen(app: Dict[str, Any], m: Dict[str, Any]) -> Dict[str, List[str]]:
    """Test in code every policy gate that depends only on a figure in the file.

    Same idea as dti_compensating_factors() in Part A: a threshold has one right answer, so
    it is checked in Python. The models keep the gates that need reading - whether a waiting
    period has been served (H2) and whether a deposit is sourced (C4).
    """
    credit = app.get("credit_history", {})
    score = app.get("credit_score", 0) or 0
    lates_12mo = credit.get("late_payments_12mo", 0) or 0
    dti, front_end, ltv = m["back_end_dti"], m["front_end_ratio"], m["ltv"]
    hard_stops: List[str] = []
    curable: List[str] = []
    to_judge: List[str] = []

    # ---- hard stops: the file cannot be approved as presented ----------------------------
    if score < 620:
        hard_stops.append(f"H1 - credit score {score} is below the 620 minimum (policy 1.1)")
    if lates_12mo > 2:
        hard_stops.append(f"H3 - {lates_12mo} late payments in the last 12 months, above the "
                          "limit of 2 (policy 1.4)")
    if dti > 50:
        hard_stops.append(f"H4 - back-end DTI {round(dti, 2)}% is above the 50% maximum (policy 2.6)")
    if m["post_closing_liquid"] < 0:
        hard_stops.append(f"H5 - liquid assets are ${abs(m['post_closing_liquid']):,.0f} short of "
                          "the cash to close (policies 3.1, 3.2)")
    if ltv > 95:
        hard_stops.append(f"H6 - LTV {round(ltv, 2)}% is above the 95% maximum (policy 4.3)")

    # ---- curable deficiencies: can be satisfied before closing ---------------------------
    if 43 < dti <= 50 and "NOT allowed" in m["dti_exception"]:
        curable.append(f"C1 - back-end DTI {round(dti, 2)}% is in the 43-50% band without the "
                       "required compensating factors (policy 2.6)")
    if front_end > 28:
        curable.append(f"C2 - front-end housing ratio {round(front_end, 2)}% is above 28% (policy 2.6)")
    if m["post_closing_liquid"] >= 0 and m["reserve_months"] < m["required_reserve_months"]:
        curable.append(f"C3 - post-closing reserves of {m['reserve_months']:.1f} months are below "
                       f"the {m['required_reserve_months']} months required (policy 3.1)")
    if 1 <= lates_12mo <= 2:
        curable.append(f"C5 - {lates_12mo} late payment(s) in the last 12 months need a letter of "
                       "explanation (policy 1.4)")
    if str(app.get("employment", {}).get("employment_gap", "")).strip().lower() == "yes":
        curable.append("C5 - the employment gap needs a letter of explanation and supporting "
                       "documents (policy 2.2)")
    payable = [c for c in credit.get("collections", [])
               if str(c.get("type", "")).lower() != "medical" and (c.get("amount", 0) or 0) > 1000]
    if payable:
        curable.append(f"C6 - non-medical collection(s) of ${sum(c['amount'] for c in payable):,.0f} "
                       "must be paid off or included in the DTI (policy 1.5)")
    if m["appraisal_gap"] < 0:
        curable.append(f"C7 - the appraised value is ${abs(m['appraisal_gap']):,.0f} below the "
                       "purchase price (policy 4.3)")
    if m["required_repairs"] > 0:
        curable.append(f"C7 - required repairs of ${m['required_repairs']:,.0f} are outstanding "
                       "(policy 4.2)")
    property_kind = f"{app.get('loan', {}).get('property_type', '')} {app.get('property', {}).get('type', '')}"
    if "condo" in property_kind.lower():
        curable.append("C8 - condominium project approval or review is outstanding (policy 4.6)")

    # ---- gates the code cannot settle: the analyses decide -------------------------------
    if (credit.get("bankruptcies", 0) or 0) > 0 or (credit.get("foreclosures", 0) or 0) > 0:
        to_judge.append("H2 - a bankruptcy or foreclosure is on file: take the waiting-period "
                        "finding from the credit analysis (policies 1.2, 1.3)")
    to_judge.append("C4 - applies only if the asset analysis classifies a deposit as UNSOURCED or "
                    "UNDOCUMENTED (policy 3.3); PAYROLL and DOCUMENTED deposits never count")
    return {"hard_stops": hard_stops, "curable": curable, "to_judge": to_judge}


def prompt_lines(items: List[str]) -> str:
    """A list as indented prompt lines ("  - none" when it is empty)."""
    return "\n".join(f"  - {item}" for item in items) or "  - none"


def analysis_precheck(state: Dict[str, Any], app: Dict[str, Any], m: Dict[str, Any]) -> Dict[str, Any]:
    """Objective checks on the four analyses, run in code before the Critic reads them.

    Two defects need no judgement: an analysis that is missing, and an analysis whose headline
    figure contradicts case_metrics(). The first runs showed the LLM failing correct analyses
    whenever the *application* was weak, so the pass/fail verdict rests on these checks and the
    Critic's own judgement goes into the review, the risk flags and the violations.

    Returns {"report": text for the prompt, "defects": [{"area", "detail"}, ...]}.
    """
    # area -> (label, unit, pattern capturing the quoted number, authoritative value,
    #          tolerance, policy thresholds that may legitimately follow the same words)
    checks = {
        "credit": [("credit score", "", r"score[^.%\d]{0,40}?(\d{3})\b",
                    float(app.get("credit_score", 0) or 0), 0.0, {580, 620, 640, 660, 700, 720, 740})],
        "income": [("back-end DTI", "%", r"DTI[^.%\d]{0,40}?(\d+(?:\.\d+)?)\s*%",
                    m["back_end_dti"], 0.11, {28, 36, 43, 50}),
                   ("housing ratio", "%",
                    r"housing(?:\s+expense)?\s+ratio[^.%\d]{0,40}?(\d+(?:\.\d+)?)\s*%",
                    m["front_end_ratio"], 0.11, {28, 35, 36})],
        "asset": [("cash to close $", "", r"\$\s?(\d[\d,]*(?:\.\d+)?)",
                   m["cash_to_close"], 1.0, None)],            # None = presence check only
        "collateral": [("LTV", "%", r"(?:LTV|loan-to-value)[^.%\d]{0,40}?(\d+(?:\.\d+)?)\s*%",
                        m["ltv"], 0.11, {75, 80, 85, 90, 95, 96.5, 97, 100})],
    }
    lines: List[str] = []
    defects: List[Dict[str, str]] = []
    for area, area_checks in checks.items():
        text = state.get(f"{area}_analysis") or ""
        if not text.strip():
            defects.append({"area": area, "detail": f"the {area} analysis is MISSING"})
            lines.append(f"- {area}: MISSING")
            continue
        notes = []
        for label, unit, pattern, expected, tolerance, thresholds in area_checks:
            quoted = [float(x.replace(",", ""))
                      for x in re.findall(pattern, text, flags=re.IGNORECASE)]
            shown = f"{round(expected, 2):g}{unit}"
            if any(abs(q - expected) <= tolerance for q in quoted):
                notes.append(f"{label}{'' if label.endswith('$') else ' '}{shown} - MATCH")
                continue
            wrong = [] if thresholds is None else [q for q in quoted if q not in thresholds]
            if wrong:
                detail = (f"{label} is quoted as {wrong[0]:g}{unit} but the authoritative "
                          f"figure is {shown}")
                defects.append({"area": area, "detail": detail})
                notes.append(f"{label} - MISMATCH")
            else:
                notes.append(f"{label.rstrip(' $')} - not quoted")
        lines.append(f"- {area}: present" + ("; " + "; ".join(notes) if notes else ""))

    defect_lines = [f"{d['area']}: {d['detail']}" for d in defects]
    report = ("\n".join(lines) + "\nOBJECTIVE DEFECTS:\n" + prompt_lines(defect_lines))
    return {"report": report, "defects": defects}


async def critic_agent_node(state: UnderwritingState) -> Dict[str, Any]:
    """
    Reviews all specialist analyses for consistency, completeness and policy compliance.

    The Critic is the single A2A service (Part F). It judges the four specialist analyses -
    which already retrieve and cite policy over MCP - against the same authoritative figures
    the specialists used (case_metrics). The Critic itself does not call the MCP tool server;
    per the architecture, MCP is reached by the four specialist agents only.

    Returns a structured verdict (pass/fail) with an optional rework_target the Supervisor
    reads to drive the rework loop.
    """
    app_data = state["sanitized_data"]
    case_id = app_data.get("case_id")

    # Same figures the specialists and the decision agent use, so the Critic cannot judge
    # against a different DTI, LTV or reserve number. case_metrics is a local calculation,
    # not an MCP call.
    metrics = case_metrics(app_data)

    # =================================================================
    # =================================================================
    system_prompt = """\
You are the Critic - the independent quality-assurance reviewer of a mortgage underwriting team.
Four specialist analysts (credit, income, asset, collateral) have each written one section of the
underwriting file. You peer-review those four analyses before the file goes to the Decision Agent.
You review the ANALYSES, not the applicant: you do not re-underwrite the loan and you do not make
the lending decision.

WHAT TO CHECK ACROSS THE FOUR ANALYSES
1. Completeness - each analysis is present and covers its own area:
   credit = score tier, payment history, derogatory events, collections;
   income = employment stability, qualifying income, back-end DTI and housing ratio;
   asset = funds to close, post-closing reserves, large deposits;
   collateral = appraised value, LTV, property condition and repairs, property type.
2. Accuracy - the figures an analysis quotes agree with the AUTHORITATIVE FIGURES. The request
   includes an ACCURACY PRE-CHECK that has already compared them in code. Rounding is not a
   discrepancy: 49.41% and 49.4% are the same figure.
3. Consistency - the analyses do not contradict one another (for example, funds called sufficient
   while the figures show a shortfall, or two analyses using different incomes).
4. Policy grounding - material findings cite a policy section.
5. Fair Lending - no reference to a protected characteristic or to a location-based proxy.

HOW TO SET EACH OUTPUT FIELD
- verdict: "pass" releases the four analyses to the Decision Agent; "fail" sends exactly one
  analysis back to its analyst for rework. The verdict depends only on the analyses, never on
  how strong the application is, and the rule is mechanical:
    * "fail" - an analysis is missing, or a headline figure it quotes contradicts the
      authoritative figure. The accuracy pre-check lists every such case as an OBJECTIVE DEFECT.
    * "pass" - there is no objective defect. This holds even when the application is weak or
      must be declined: an analysis that correctly reports a failed requirement is a GOOD
      analysis. The file's problems go in risk_flags and policy_violations, where the Decision
      Agent acts on them - they are never a reason to fail the review.
  The request applies this rule for you on the line "VERDICT FOR THIS REVIEW": copy that value
  exactly. Never fail a review over a difference you cannot state as two different numbers.
- rework_target: copy it from the same line. On a "fail" it is the analysis named in the FIRST
  objective defect, as one lowercase word - credit, income, asset or collateral. On a "pass" it
  must be null.
- review: 120 to 200 words of plain text. Begin with "PASS - " or "FAIL - " to match the verdict,
  followed by the reason in one sentence. On a fail, tell the named analyst exactly what to
  correct, quoting the wrong figure and the authoritative one (your review is sent back to them
  as the rework request). Then summarise what the four analyses agree on, any observation under
  checks 1 to 5, and the risk picture of the file for the Decision Agent.
- policy_violations: the requirements the APPLICATION fails. Restate every hard stop and every
  curable deficiency of the POLICY PRE-SCREEN as one short item with its policy section, and add
  one of your own only when an analysis establishes it (for example a bankruptcy still inside
  its waiting period, or an unsourced deposit). A figure inside its limit is not a violation,
  and neither is a back-end DTI between 43% and 50% whose exception is ALLOWED. Use an empty
  list for a clean file.
- risk_flags: the most important weaknesses of the application, most serious first, at most 6
  short items, each with its figure and policy section - a failed requirement, a ratio that is
  acceptable only through an exception, a derogatory event, an unsourced deposit, a property
  defect. A figure that simply meets its limit is NOT a risk flag; a clean file has one or two
  items, or none.
"""

    # User prompt: the code-computed references first (figures, policy pre-screen and the
    # accuracy pre-check that fixes the verdict), then the four analyses as written.
    precheck = analysis_precheck(state, app_data, metrics)
    screen = policy_prescreen(app_data, metrics)
    # The verdict rule is mechanical, so it is applied here and handed to the model as a fact.
    objective_verdict = "fail" if precheck["defects"] else "pass"
    objective_target = precheck["defects"][0]["area"] if precheck["defects"] else None
    user_prompt = f"""\
Peer-review the four specialist analyses for mortgage application {case_id}.

AUTHORITATIVE FIGURES (computed in code from the application)
{format_authoritative_figures(app_data, metrics)}

POLICY PRE-SCREEN (computed in code from the figures - the requirements the application fails)
Hard stops:
{prompt_lines(screen['hard_stops'])}
Curable deficiencies:
{prompt_lines(screen['curable'])}

ACCURACY PRE-CHECK (run in code on the four analyses - this decides the verdict)
{precheck['report']}
VERDICT FOR THIS REVIEW (the verdict rule applied in code - copy both values exactly)
  verdict = {objective_verdict}
  rework_target = {objective_target or 'null'}

CREDIT ANALYSIS
{state.get('credit_analysis') or 'MISSING - no credit analysis was provided'}

INCOME ANALYSIS
{state.get('income_analysis') or 'MISSING - no income analysis was provided'}

ASSET ANALYSIS
{state.get('asset_analysis') or 'MISSING - no asset analysis was provided'}

COLLATERAL ANALYSIS
{state.get('collateral_analysis') or 'MISSING - no collateral analysis was provided'}

Return your review, risk_flags, policy_violations, verdict and rework_target.
"""

    # Per-call structured LLM: a dedicated ChatOpenAI with an explicit timeout,
    # called SYNCHRONOUSLY via asyncio.to_thread() so the A2A background thread
    # does not hit cross-event-loop issues with newer anyio/httpx.
    _critic_base = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        base_url=os.environ["OPENAI_API_BASE"],
        request_timeout=180,
    )
    _critic_llm = _critic_base.with_structured_output(CriticReview)
    _messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    result: CriticReview = await asyncio.to_thread(_critic_llm.invoke, _messages)

    # Guard, in the same spirit as decision_band() for the Decision Agent's label: once the
    # pre-check has run the verdict is a fact, so it is not left to the model. In test runs the
    # model failed sound analyses of a weak file for reasons such as "states the cash to close
    # as $41,000 instead of $41,000", and each wrong fail cost a full specialist re-run. If the
    # model's verdict or target differs, the code's value is used and the review says so; the
    # model's comments are kept for the Decision Agent and the audit trail.
    model_call = (result.verdict, result.rework_target if result.verdict == "fail" else None)
    if model_call != (objective_verdict, objective_target):
        basis = (precheck["defects"][0]["detail"] if precheck["defects"] else
                 "all four analyses are present and their headline figures match the "
                 "authoritative figures")
        returned = "pass" if result.verdict == "pass" else f"fail for {result.rework_target}"
        result = result.model_copy(update={
            "verdict": objective_verdict,
            "rework_target": objective_target,
            "review": (f"{objective_verdict.upper()} - {basis} (verdict set by the accuracy "
                       f"pre-check; the reviewing model returned {returned}). "
                       f"Reviewer's comments: {result.review}"),
        })

    valid_targets = {"credit", "income", "asset", "collateral"}
    if result.verdict == "pass":
        validated_target = None
    elif result.rework_target in valid_targets:
        validated_target = result.rework_target
    else:
        raise ValueError("Critic fail verdict must name exactly one valid specialist in rework_target")

    return {
        "critic_review": result.review,
        "critic_verdict": result.verdict,
        "risk_flags": result.risk_flags,
        "policy_violations": result.policy_violations,
        "rework_target": validated_target,
        # The critic's own text is screened for Fair Lending language too
        "bias_flags": detect_bias_signals(result.review, app_data),
        "reasoning_chain": [
            f"Critic (A2A response): verdict={result.verdict}, rework_target={result.rework_target}"
        ],
    }

print("✅ Critic Agent created (structured verdict + rework_target; no MCP - judges the analyses)!")
