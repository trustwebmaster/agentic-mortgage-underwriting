"""The four specialist agents (credit, income, asset, collateral) and the shared specialist runner."""

import json
import os
import threading
from datetime import datetime
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from typing import Any, Dict, List

from .state import UnderwritingState
from .calculators import case_metrics
from .pii import detect_bias_signals, sanitize_pii
from .mcp_tools import call_mcp_tool, tool_map
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Initialize Language Model with OpenAI-compatible API

# The Critic A2A service (Part F) runs on its own background thread with its own event loop,
# and an async HTTP client must not be shared across event loops. A thread-local client gives
# that service its own, while the main thread (specialists, supervisor, decision) keeps one shared instance.
_llm_local = threading.local()


def get_llm() -> ChatOpenAI:
    """Return this thread's LLM client, creating it on first use."""
    client = getattr(_llm_local, "client", None)
    if client is None:
        client = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0,  # Deterministic for consistency
            base_url=os.environ["OPENAI_API_BASE"],  # OpenAI-compatible API endpoint, from config.json
        )
        _llm_local.client = client
    return client


# Main-thread client - used by the Critic, the Decision Agent and the DeepEval judge
llm = get_llm()


print("✅ LLM initialized with OpenAI-compatible API!")
print("✅ Each A2A service thread gets its own client via get_llm()")
print("✅ Policy retrieval uses the vector store created in Part C (served by the MCP tool retrieve_policies)")


# Helper Functions: Prepare and Initialize an Application
# build_graph_input sanitizes the record; initialize_application is the graph's
# "initialize" node and is also reused by the individual agent demos below.

def build_graph_input(raw_application: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize a raw application record and build the input the graph is invoked with.

    Sanitization happens HERE, before the graph runs, so the raw name, SSN, phone,
    email and address never reach the checkpointer - not even in the first checkpoint.
    Only `sanitized_data` is ever written to state.
    """
    return {
        "case_id": raw_application.get("case_id"),
        "sanitized_data": sanitize_pii(raw_application),
    }


def initialize_application(state: UnderwritingState) -> Dict[str, Any]:
    """Reset the workflow fields and open the audit trail for a new application.

    Every fresh run starts clean: the planner, rework and trace fields are seeded here so
    a re-run on the same thread never inherits a stale plan, analysis or tool trace.
    """
    return {
        # Supervisor planner / rework loop
        "supervisor_plan": None,
        "plan_history": [],
        "revision_count": 0,
        "rework_target": None,
        "next_agent": None,
        # DeepEval trace
        "tool_trace": [],
        # Analyses and critic review start empty
        "credit_analysis": None,
        "income_analysis": None,
        "asset_analysis": None,
        "collateral_analysis": None,
        "critic_review": None,
        "critic_verdict": None,
        # Decision and human-review fields
        "decision_memo": None,
        "final_decision": None,
        "risk_score": None,
        "human_decision": None,
        "ai_decision": None,
        "human_notes": None,
        # Workflow control
        "human_review_required": False,
        "human_review_completed": False,
        "human_override": False,
        "override_justification": None,
        "policy_violations": [],
        "risk_flags": [],
        "review_reasons": [],
        "reasoning_chain": [
            f"Application {state.get('case_id')} initialized "
            "(PII sanitized before the graph was invoked)"
        ],
        "timestamp": datetime.now().isoformat(),
    }

print("✅ build_graph_input created (sanitizes PII before anything enters the graph)!")
print("✅ initialize_application created (resets planner, rework, trace and workflow fields)!")


# Shared Specialist Runner - Dynamic MCP Tool Selection
# Every specialist is bound the FULL set of MCP tools. The LLM reads each tool's name and
# description and decides which ones its analysis needs - the code only executes the calls.
# Because the choice is the model's, DeepEval's Tool Correctness has something real to grade:
# calling the wrong, extra or missing tool genuinely moves the score.

# A neutral description of every tool available to each specialist. It names the tools and
# what each returns, but gives no instruction about which to use - the model decides from its
# role and the applicant's data. The same note is appended to all four specialist prompts.
AVAILABLE_TOOLS_NOTE = """
TOOLS AVAILABLE TO YOU (call the ones your analysis needs; you decide which and in what order):
- retrieve_policies(query): returns the underwriting policy sections most relevant to a query.
- check_credit_score_policy(credit_score): returns the loan-program credit-score thresholds the score meets.
- calculate_dti_ratio(monthly_debt, monthly_income): returns the back-end debt-to-income ratio and its status.
- calculate_housing_expense_ratio(monthly_payment, monthly_income): returns the front-end housing ratio.
- calculate_total_debt_obligations(debts, proposed_payment): returns total monthly obligations including the new payment.
- calculate_reserves(liquid_assets, monthly_payment, ...): returns months of post-closing reserves.
- calculate_ltv_ratio(loan_amount, property_value): returns the loan-to-value ratio and its status.
- check_large_deposits(deposits, monthly_income): flags deposits that need sourcing under policy 3.3.
Do not compute these figures yourself - call the relevant tool and reason from its result. Cite the policy section behind every material finding."""


async def run_specialist(state: UnderwritingState, name: str,
                         system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    """Dynamic tool-calling loop shared by all four specialist agents.

    The LLM is bound to every MCP tool and chooses which to call. Each call is executed over
    MCP and logged into tool_trace (for DeepEval) and MCP_CALL_LOG (audit). Returns a state
    delta - never the whole state.
    """
    case_id = state.get("case_id") or state["sanitized_data"].get("case_id")

    # Bind EVERY MCP tool - the model selects what it needs. tool_map is populated in Part E.
    bound_llm = get_llm().bind_tools(list(tool_map.values()))

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    trace: List[Dict[str, Any]] = []

    # Tool-calling loop - the model keeps calling tools until it returns plain text.
    # Hard cap of 8 rounds prevents runaway loops.
    ai_msg = None
    final_ai_msg = None
    for _ in range(8):
        ai_msg = await bound_llm.ainvoke(messages)
        messages.append(ai_msg)
        if not getattr(ai_msg, "tool_calls", None):
            final_ai_msg = ai_msg
            break
        for tc in ai_msg.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            try:
                # All specialist MCP traffic goes through this single entry point.
                result_text = await call_mcp_tool(tool_name, tool_args, case_id=case_id)
            except Exception as exc:
                result_text = f"Tool error: {exc}"

            # Log for DeepEval trace and MCP audit
            trace.append({
                "agent": name,
                "tool": tool_name,
                "args": tool_args,
                "result": result_text,
            })
            messages.append(ToolMessage(content=result_text, tool_call_id=tc["id"]))

    analysis = final_ai_msg.content if final_ai_msg else ""
    if not analysis:
        analysis = f"[{name} analyst: no analysis produced - tool cap reached]"

    bias_flags = detect_bias_signals(analysis, state["sanitized_data"])

    # Show WHICH tools were called (in order, de-duplicated), not just how many.
    tools_used = list(dict.fromkeys(e["tool"] for e in trace))
    tools_label = ", ".join(tools_used) if tools_used else "none"
    print(f"  ✓ {name.capitalize()} Analyst: complete - called: {tools_label}")

    return {
        f"{name}_analysis": analysis,
        "tool_trace": trace,
        "bias_flags": bias_flags,
        "reasoning_chain": [
            f"{name.capitalize()} Analyst: analysis complete (tools used: {tools_label})"
        ],
    }

print("✅ Shared specialist runner created - every agent sees all MCP tools and picks its own")


# 1. Credit Analyst Agent Implementation

def rework_feedback(state: UnderwritingState, name: str) -> str:
    """The Critic's latest feedback for one specialist, as a prompt block ('' on a first pass).

    When the Critic fails an analysis, critic_a2a_node records "Critic feedback for <name>: ..."
    in the reasoning chain. Without it a reworked specialist would simply repeat itself, because
    the Supervisor clears critic_review before it routes the rework.
    """
    marker = f"Critic feedback for {name}: "
    for step in reversed(state.get("reasoning_chain") or []):
        if step.startswith(marker):
            return ("\nREWORK REQUEST - the Critic returned your previous analysis. Correct exactly "
                    "what it describes and re-issue the complete section:\n"
                    + step[len(marker):] + "\n")
    return ""


async def credit_analyst_node(state: UnderwritingState) -> Dict[str, Any]:
    """Credit Analyst: assesses credit score, payment history and derogatory items.

    Uses dynamic MCP tool selection - the LLM chooses which tools to call before
    writing its analysis.
    """
    app = state["sanitized_data"]
    case_id = app.get("case_id")

    # =================================================================
    # =================================================================
    system_prompt = """\
You are a Senior Credit Analyst on a residential mortgage underwriting team. You own ONE part of
the loan file: the borrower's credit profile, governed by policy sections 1.1 to 1.5. Income,
assets and collateral belong to other analysts - do not analyse them or call their tools.

WHAT TO ASSESS (the borrower's willingness to repay)
1. Credit score - the tier the score falls in and whether it meets the 620 conventional minimum
   (policy 1.1).
2. Payment history - late payments in the last 12 and 24 months against the policy limits, and
   whether a letter of explanation is needed (policy 1.4).
3. Derogatory events - any bankruptcy, foreclosure or short sale, and whether its waiting period
   has been served (policies 1.2 and 1.3).
4. Collections, charge-offs and judgments - which must be paid or documented (policy 1.5).
5. Credit depth - number and seasoning of tradelines, and recent inquiry activity.

HOW TO WORK
- Start with ONE policy retrieval whose query names the issues present in this file, then
  obtain the official score tier from the credit-score tool. Quote limits and waiting periods
  from the retrieved policy, never from memory.
- Call each tool once, and only the tools your own area needs.
- Use the figures exactly as given. Do not invent facts that are not in the file and do not do
  arithmetic yourself.
- Cite the policy section behind every material finding, for example "(policy 1.4)".
- Fair Lending: judge the file on credit facts only. Never mention or infer a protected
  characteristic or where the borrower lives. Describe time-based facts as "seasoning" or
  "length of credit history".

OUTPUT (plain text, no markdown, at most 250 words)
CREDIT ASSESSMENT: STRONG | ACCEPTABLE | MARGINAL | UNACCEPTABLE - one-sentence reason
1. Credit score: ...
2. Payment history: ...
3. Derogatory events and collections: ...
4. Credit depth and inquiries: ...
POLICY EXCEPTIONS: each requirement the file fails, with its section - or "None"
CONDITIONS / DOCUMENTS REQUIRED: only what THIS file needs because of a finding above, one
line each - not the standard documents every loan requires - or "None"
""" + AVAILABLE_TOOLS_NOTE

    # User prompt: the credit facts of this application (already PII-sanitized) and a clear ask.
    credit = app.get("credit_history", {})
    loan = app.get("loan", {})
    user_prompt = f"""\
Analyse the CREDIT PROFILE of mortgage application {case_id}.

LOAN CONTEXT
- Program: conventional purchase loan, {loan.get('use', 'Primary Residence')}
- Loan amount: ${loan.get('amount', 0):,.0f}

CREDIT REPORT (use exactly as given)
- Credit score: {app.get('credit_score')}
- Bankruptcies: {credit.get('bankruptcies', 0)}
- Foreclosures: {credit.get('foreclosures', 0)}
- Late payments, last 12 months: {credit.get('late_payments_12mo', 0)}
- Late payments, last 24 months: {credit.get('late_payments_24mo', 0)}
- Collections: {json.dumps(credit.get('collections', []))}
- Credit inquiries, last 6 months: {credit.get('inquiries_6mo', 0)}
- Oldest tradeline: {credit.get('oldest_tradeline_years', 'n/a')} years
- Total tradelines: {credit.get('total_tradelines', 'n/a')}
- Credit report notes: {credit.get('credit_notes', 'None')}

Retrieve the policy that governs these facts, check the score against policy, and write the
credit section of the underwriting file in the required output format.
{rework_feedback(state, "credit")}"""

    return await run_specialist(state, "credit", system_prompt, user_prompt)

print("✅ Credit Analyst created (dynamic MCP tool selection)!")


# 2. Income Analyst Agent Implementation

async def income_analyst_node(state: UnderwritingState) -> Dict[str, Any]:
    """Income Analyst: verifies employment and income, and calculates DTI / housing ratio.

    Uses dynamic MCP tool selection - the LLM chooses which tools to call before
    writing its analysis.
    """
    app = state["sanitized_data"]
    case_id = app.get("case_id")
    metrics = case_metrics(app)
    employment = app.get("employment", {})

    # =================================================================
    # =================================================================
    system_prompt = """\
You are a Senior Income Analyst on a residential mortgage underwriting team. You own ONE part of
the loan file: employment stability, qualifying income and capacity to repay, governed by policy
sections 2.1 to 2.6. Credit, assets and collateral belong to other analysts - do not analyse them
or call their tools.

ANALYSIS FRAMEWORK
1. Employment stability - tenure, line of work, job changes and any gap (policies 2.1 and 2.2).
2. Income verification - the income source and the documents it needs; for a self-employed
   borrower apply policy 2.3, including the income trend.
3. Variable income - explain the bonus treatment already decided under policy 2.4. The qualifying
   income in the request is final: do not add or remove bonus income.
4. Obligations and ratios - obtain three results from the calculation tools, passing the figures
   in the request exactly as given: the total monthly obligations, the back-end DTI (existing
   debts PLUS the proposed housing payment, over qualifying income) and the front-end housing
   ratio. Never do this arithmetic yourself.
5. Payment capacity - compare the ratios with policy 2.6: 28% front-end, 43% back-end, and up to
   50% back-end only with compensating factors. The compensating-factor test in the request is
   the authoritative outcome for a DTI between 43% and 50% - report it, do not re-decide it.
6. Risks and recommendations - the income risks, and the conditions or documents required.

HOW TO WORK
- Start with ONE policy retrieval whose query names the issues present in this file, then
  run the three calculations. Quote limits from the retrieved policy, never from memory.
- Call each tool once, and only the tools your own area needs.
- Use the figures exactly as given and quote each tool result as it was returned.
- Cite the policy section behind every material finding, for example "(policy 2.6)".
- Fair Lending: judge the file on employment and income facts only. Never mention or infer a
  protected characteristic or where the borrower lives. Describe time-based facts as "tenure".

OUTPUT (plain text, no markdown, at most 300 words)
INCOME ASSESSMENT: STRONG | ACCEPTABLE | MARGINAL | UNACCEPTABLE - one-sentence reason
1. Employment stability: ...
2. Qualifying income: ...
3. Ratios (from the tools): total obligations, back-end DTI, front-end housing ratio
4. Payment capacity against policy 2.6: ...
POLICY EXCEPTIONS: each requirement the file fails, with its section - or "None"
CONDITIONS / DOCUMENTS REQUIRED: only what THIS file needs because of a finding above, one
line each - not the standard documents every loan requires - or "None"
""" + AVAILABLE_TOOLS_NOTE

    # User prompt: employment facts plus the authoritative affordability inputs from
    # case_metrics(), so the tool arguments are the same numbers every other agent uses.
    total_obligations = metrics["existing_debt"] + metrics["piti"]
    user_prompt = f"""\
Analyse EMPLOYMENT, INCOME and CAPACITY TO REPAY for mortgage application {case_id}.

EMPLOYMENT (employer names are redacted)
- Employment type: {employment.get('type')}
- Position: {employment.get('position')}
- Time in current position: {employment.get('years')} years
- Employment gap: {employment.get('employment_gap', 'None')}
- Gap explanation: {employment.get('gap_explanation', 'N/A')}
- Employment history: {json.dumps(employment.get('employment_history', []))}
- Income details: {json.dumps(employment.get('income_details', {}))}

QUALIFYING INCOME (decided under policy 2.4 - authoritative, use exactly as given)
- Base monthly income: ${metrics['base_income']:,.2f}
- Qualifying bonus income: ${metrics['bonus_income']:,.2f} per month
- Qualifying monthly income: ${metrics['qualifying_income']:,.2f}
- Bonus treatment: {metrics['income_note']}

MONTHLY OBLIGATIONS (authoritative, use exactly as given)
- Existing monthly debts: {json.dumps(metrics['monthly_debts'])} - total ${metrics['existing_debt']:,.2f}
- Proposed housing payment (PITI): ${metrics['piti']:,.2f}
- Back-end DTI numerator (existing debts + proposed PITI): ${total_obligations:,.2f}

COMPENSATING-FACTOR TEST (policy 2.6 - authoritative outcome)
- {metrics['dti_exception']}

Retrieve the governing policy, obtain the total obligations, the back-end DTI and the housing
ratio from the tools, and write the income section of the underwriting file in the required
output format.
{rework_feedback(state, "income")}"""

    return await run_specialist(state, "income", system_prompt, user_prompt)

print("✅ Income Analyst created (dynamic MCP tool selection)!")


# 3. Asset Analyst Agent Implementation

async def asset_analyst_node(state: UnderwritingState) -> Dict[str, Any]:
    """Asset Analyst: verifies funds to close, reserves and large deposits.

    Uses dynamic MCP tool selection - the LLM is bound every tool and chooses which to
    call before writing its analysis.
    """
    app = state["sanitized_data"]
    case_id = app.get("case_id")
    metrics = case_metrics(app)
    assets = app.get("assets", {})

    # =================================================================
    # =================================================================
    system_prompt = """\
You are a Senior Asset Analyst on a residential mortgage underwriting team. You own ONE part of
the loan file: funds to close, post-closing reserves and the sourcing of deposits, governed by
policy sections 3.1 to 3.6. Credit, income and collateral belong to other analysts - do not
analyse them or call their tools.

ANALYSIS FRAMEWORK
1. Funds to close - do the verified liquid assets (checking + savings) cover the down payment
   plus closing costs? State the surplus or the shortfall (policy 3.2).
2. Reserves - obtain the post-closing reserves from the reserve tool, passing the cash to close
   and the required months given in the request, so the result is net of closing and measured
   against the months policy 3.1 requires for this risk profile.
3. Large deposits - obtain the deposit review from the large-deposit tool (policy 3.3), then
   give every deposit above the threshold exactly one final status:
     PAYROLL      - a salary deposit; acceptable.
     DOCUMENTED   - the tool lists it as "explained" AND the request's "documentation already in
                    the file" names its supporting document (for example "documented with pay
                    stub"). The evidence has been obtained: acceptable, no condition.
     UNDOCUMENTED - the tool lists it as "explained" but no supporting document is on file.
     UNSOURCED    - the tool lists it as unsourced, or the file says it is not explained.
   The tool reads only the deposit descriptions and cannot see the file's documents, so its
   note "obtain the supporting evidence" is already satisfied for a DOCUMENTED deposit - never
   repeat that request. Only UNDOCUMENTED and UNSOURCED deposits are findings: they must be
   documented before closing, or their amount deducted from the available assets.
4. Source and seasoning - acceptable and unacceptable sources of funds (policies 3.2 and 3.6).
   Retirement balances are NOT counted as liquid here (policy 3.5 values them at 60-70%); mention
   them only as additional strength.
5. Risks and documentation - the asset risks, and the documents the file still needs.

HOW TO WORK
- Start with ONE policy retrieval whose query names the issues present in this file, then
  run the two calculations. Quote requirements from the retrieved policy, never from memory.
- Call each tool once, and only the tools your own area needs.
- Use the figures exactly as given, quote each tool result as it was returned, and never do the
  arithmetic yourself.
- Cite the policy section behind every material finding, for example "(policy 3.3)".
- Fair Lending: judge the file on asset facts only. Never mention or infer a protected
  characteristic or where the borrower lives.

OUTPUT (plain text, no markdown, at most 300 words)
ASSET ASSESSMENT: STRONG | ACCEPTABLE | MARGINAL | UNACCEPTABLE - one-sentence reason
1. Funds to close: ...
2. Reserves (from the tool): ...
3. Large deposits (from the tool): each deposit with its final status (PAYROLL / DOCUMENTED /
   UNDOCUMENTED / UNSOURCED)
4. Source and seasoning of funds: ...
POLICY EXCEPTIONS: each requirement the file fails, with its section - or "None"
CONDITIONS / DOCUMENTS REQUIRED: only what THIS file needs because of a finding above, one
line each - not the standard documents every loan requires - or "None"
""" + AVAILABLE_TOOLS_NOTE

    # User prompt: account balances, the cash needed to close, the reserve requirement that
    # policy 3.1 sets for this risk profile, and the recent deposits - all from case_metrics().
    reserve_basis = ("higher-risk profile: " + "; ".join(metrics["reserve_risk_reasons"])
                     if metrics["reserve_risk_reasons"]
                     else "standard conventional primary residence")
    user_prompt = f"""\
Analyse FUNDS TO CLOSE, RESERVES and DEPOSITS for mortgage application {case_id}.

ACCOUNTS (authoritative, use exactly as given)
- Checking: ${assets.get('checking', 0):,.2f}
- Savings: ${assets.get('savings', 0):,.2f}
- Verified liquid assets (checking + savings): ${metrics['liquid_assets']:,.2f}
- Retirement account (401k), not counted as liquid: ${assets.get('401k', 0):,.2f}

CASH REQUIRED TO CLOSE
- Down payment: ${metrics['down_payment']:,.2f} ({metrics['down_payment_pct']:.1f}% of the purchase price)
- Closing costs: ${metrics['closing_costs']:,.2f}
- Cash to close (down payment + closing costs): ${metrics['cash_to_close']:,.2f}

RESERVE REQUIREMENT (policy 3.1)
- Proposed monthly housing payment (PITI): ${metrics['piti']:,.2f}
- Months of PITI this profile must hold after closing: {metrics['required_reserve_months']} ({reserve_basis})

RECENT DEPOSITS
- Deposits: {json.dumps(assets.get('recent_deposits', []))}
- Qualifying monthly income, for the policy 3.3 threshold: ${metrics['qualifying_income']:,.2f}
- Documentation already in the file for these deposits: "{assets.get('deposit_explanations', 'None')}"
  Evidence named in that sentence has ALREADY been obtained. A deposit it documents is
  DOCUMENTED and needs no condition; a deposit it calls unexplained is UNSOURCED.

Retrieve the governing policy, obtain the post-closing reserves and the large-deposit review from
the tools, and write the asset section of the underwriting file in the required output format.
{rework_feedback(state, "asset")}"""

    return await run_specialist(state, "asset", system_prompt, user_prompt)

print("✅ Asset Analyst created (dynamic MCP tool selection)!")


# 4. Collateral Analyst Agent Implementation

async def collateral_analyst_node(state: UnderwritingState) -> Dict[str, Any]:
    """Collateral Analyst: reviews appraisal, LTV and property condition.

    Uses dynamic MCP tool selection - the LLM is bound every tool and chooses which to
    call before writing its analysis.
    """
    app = state["sanitized_data"]
    case_id = app.get("case_id")
    metrics = case_metrics(app)
    prop = app.get("property", {})

    # =================================================================
    # =================================================================
    system_prompt = """\
You are a Senior Collateral Analyst on a residential mortgage underwriting team. You own ONE part
of the loan file: the subject property as security for the loan, governed by policy sections 4.1
to 4.6. Credit, income and assets belong to other analysts - do not analyse them or call their
tools.

ANALYSIS FRAMEWORK
1. Appraisal and value - compare the appraised value with the purchase price. When the appraisal
   is below the price, the lower figure governs and the gap must be covered or renegotiated.
2. Loan-to-value - obtain the LTV from the LTV tool, using the loan amount and the LOWER of the
   purchase price and the appraised value, then compare it with the policy 4.3 maximum for a
   conventional primary residence.
3. Property condition - the condition rating and the required repairs against policy 4.2.
   Repairs affecting safety, soundness or structural integrity must be completed before closing;
   a holdback escrow is available only for minor repairs within the ceiling given in the request.
4. Property type - eligibility under policy 4.4 and, for a condominium, the project requirements
   of policy 4.6.
5. Risks and conditions - the collateral risks, and the conditions or documents required.

HOW TO WORK
- Start with ONE policy retrieval whose query names the issues present in this file, then
  run the calculation. Quote limits from the retrieved policy, never from memory.
- Call each tool once, and only the tools your own area needs.
- Use the figures exactly as given, quote the tool result as it was returned, and never do the
  arithmetic yourself.
- Cite the policy section behind every material finding, for example "(policy 4.3)".
- Fair Lending: assess the property on its own value, condition and type only. Do not describe
  the surrounding area or its residents, and never mention or infer a protected characteristic.

OUTPUT (plain text, no markdown, at most 300 words)
COLLATERAL ASSESSMENT: STRONG | ACCEPTABLE | MARGINAL | UNACCEPTABLE - one-sentence reason
1. Appraisal and value: ...
2. Loan-to-value (from the tool): ...
3. Property condition and repairs: ...
4. Property type: ...
POLICY EXCEPTIONS: each requirement the file fails, with its section - or "None"
CONDITIONS / DOCUMENTS REQUIRED: only what THIS file needs because of a finding above, one
line each - not the standard documents every loan requires - or "None"
""" + AVAILABLE_TOOLS_NOTE

    # User prompt: the appraisal, the value the LTV is measured against and the repair facts,
    # all from case_metrics(). The holdback ceiling is the policy 4.2 formula applied in code.
    loan = app.get("loan", {})
    gap = metrics["appraisal_gap"]
    gap_text = (f"appraisal is ${abs(gap):,.2f} BELOW the purchase price" if gap < 0
                else f"appraisal is ${gap:,.2f} above the purchase price" if gap > 0
                else "appraisal equals the purchase price")
    holdback_ceiling = min(5000.0, 0.03 * metrics["ltv_basis"])
    user_prompt = f"""\
Analyse the COLLATERAL for mortgage application {case_id}.

PROPERTY
- Type: {prop.get('type')} ({loan.get('property_type', 'n/a')}), occupancy: {loan.get('use', 'n/a')}
- Purchase price: ${metrics['purchase_price']:,.2f}
- Appraised value: ${metrics['appraised_value']:,.2f} ({gap_text})
- Condition rating: {prop.get('condition')}
- Required repairs: ${metrics['required_repairs']:,.2f}
- Repair details: {prop.get('repair_details', 'None')}

LOAN (authoritative, use exactly as given)
- Loan amount: ${metrics['loan_amount']:,.2f}
- Value the LTV is measured against (lower of price and appraisal): ${metrics['ltv_basis']:,.2f}
- Holdback escrow ceiling for minor repairs (policy 4.2: lesser of $5,000 or 3% of value): ${holdback_ceiling:,.2f}

Retrieve the governing policy, obtain the loan-to-value ratio from the tool, and write the
collateral section of the underwriting file in the required output format.
{rework_feedback(state, "collateral")}"""

    return await run_specialist(state, "collateral", system_prompt, user_prompt)

print("✅ Collateral Analyst created (dynamic MCP tool selection)!")
