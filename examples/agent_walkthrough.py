"""Step-by-step walkthrough: policy retrieval, MCP tools, then each agent run on test case 1.

Run from the repo root:  python -m examples.agent_walkthrough"""

import asyncio
import re

from mortgage_underwriting.state import apply_delta
from mortgage_underwriting.calculators import calculator_tools
from mortgage_underwriting.policy_rag import retrieve_relevant_policies, vectorstore
from mortgage_underwriting.test_data import test_case_1
from mortgage_underwriting.mcp_tools import call_mcp_tool
from mortgage_underwriting.specialists import (
    asset_analyst_node,
    build_graph_input,
    collateral_analyst_node,
    credit_analyst_node,
    income_analyst_node,
    initialize_application,
)
from mortgage_underwriting.critic_a2a import critic_a2a_node
from mortgage_underwriting.decision import decision_agent_node


# Test the tools directly (before serving them over MCP)
# Each calculator is a plain function and the RAG retriever is a plain function too.
# Here we call them in-process to confirm they work and return sensible results.

print("="*80)
print("🧪 DIRECT TOOL TESTS (in-process)")
print("="*80)

# --- Calculators ---
direct_checks = [
    ("calculate_dti_ratio",              {"monthly_debt": 3800, "monthly_income": 12500}),
    ("calculate_ltv_ratio",             {"loan_amount": 400000, "property_value": 515000}),
    ("calculate_housing_expense_ratio", {"monthly_payment": 3200, "monthly_income": 12500}),
    ("calculate_reserves",              {"liquid_assets": 185000, "monthly_payment": 3200,
                                         "required_months": 2, "cash_to_close": 112000}),
    ("check_credit_score_policy",       {"credit_score": 760}),
    ("calculate_total_debt_obligations",{"debts": {"car_loan": 1200, "student_loan": 800},
                                         "proposed_payment": 3200}),
    ("check_large_deposits",            {"deposits": [{"amount": 22000, "date": "2024-12-15",
                                                       "description": "Annual bonus"}],
                                         "monthly_income": 14166.67}),
]
direct_fns = {fn.__name__: fn for fn in calculator_tools}
for name, args in direct_checks:
    result = direct_fns[name](**args)
    print(f"✅ {name}")
    print(f"     → {result.splitlines()[0][:110]}")

# --- RAG retriever ---
rag_query = "income verification requirements for self-employed borrowers"
policy_text = retrieve_relevant_policies(rag_query, vectorstore)
sections = re.findall(r"\[Policy ([^\]]+)\]", policy_text)
print("✅ retrieve_policies")
print(f"     → query: '{rag_query}'")
print(f"     → returned {len(policy_text):,} characters; sections: {sections}")

print()
print("All tools work in-process. Next we serve them from an MCP server and call them the same way.")


# Test the SAME tools over MCP - the result must match the direct call
# Having tested each tool in-process, we now call it across the MCP boundary and
# assert the answer is identical - proving the protocol wiring is correct.

mcp_test_inputs = {
    "calculate_dti_ratio": {"monthly_debt": 3800, "monthly_income": 12500},
    "calculate_ltv_ratio": {"loan_amount": 400000, "property_value": 515000},
    "calculate_reserves": {"liquid_assets": 185000, "monthly_payment": 3200,
                           "required_months": 2, "cash_to_close": 112000},
    "calculate_housing_expense_ratio": {"monthly_payment": 3200, "monthly_income": 12500},
    "check_credit_score_policy": {"credit_score": 760},
    "check_large_deposits": {"deposits": [{"amount": 22000, "date": "2024-12-15",
                                           "description": "Annual bonus"},
                                          {"amount": 12500, "date": "2024-11-30",
                                           "description": "Regular salary"}],
                             "monthly_income": 14166.67},
    "calculate_total_debt_obligations": {"debts": {"car_loan": 1200, "student_loan": 800},
                                         "proposed_payment": 3200},
}

print("=" * 80)
print("🧪 MCP ROUND-TRIP TESTS (same tools, now served over MCP)")
print("=" * 80)

# Calculator tools: the MCP result must match the direct (in-process) call exactly
direct_fns = {fn.__name__: fn for fn in calculator_tools}
for name, args in mcp_test_inputs.items():
    via_mcp = asyncio.run(call_mcp_tool(name, args))
    direct = direct_fns[name](**args)
    assert via_mcp == direct, (
        f"MCP round-trip mismatch for {name}: via MCP={via_mcp!r}, direct={direct!r}"
    )
    print(f"✅ match  {name}")
    print(f"          → {via_mcp.splitlines()[0][:110]}")

# RAG tool over MCP
policy_text = asyncio.run(call_mcp_tool("retrieve_policies",
                                  {"query": "income verification self-employed borrowers"}))
assert policy_text.strip(), "retrieve_policies returned empty policy text"
print(f"✅ retrieve_policies returned {len(policy_text):,} characters")
print(f"          → {policy_text[:110]}...")


# Test Case 01 - Credit Analyst

print("="*80)
print("TEST CASE 01: CREDIT ANALYST")
print("="*80)
print()
print("📋 OBJECTIVE: Demonstrate the Credit Analyst's responsibilities and analysis")
print()

# Minimal starting state for the single-agent demos. build_graph_input sanitizes the
# record first, exactly as the full workflow does, so the demos see the same data the
# graph nodes would see.
initial_inputs = {
    **build_graph_input(test_case_1),
    "bias_flags": [],
    "reasoning_chain": [],
}

# Run initialization (resets the workflow fields), then the Credit Analyst.
# apply_delta merges each node's return value the same way the graph's reducers do.
TC_01_state_0 = apply_delta(initial_inputs, initialize_application(initial_inputs))
TC_01_state_1 = apply_delta(TC_01_state_0, asyncio.run(credit_analyst_node(TC_01_state_0)))

print("="*80)
print("📊 CREDIT ANALYST RESULTS")
print("="*80)
print()
print("📌 Case ID:", TC_01_state_1.get("case_id"))
print()
print("💳 CREDIT ANALYSIS:")
print("-" * 80)
print(TC_01_state_1.get("credit_analysis", "No analysis generated"))
print()
print("🚩 Bias Flags:", len(TC_01_state_1.get("bias_flags", [])))
for flag in TC_01_state_1.get("bias_flags", []):
    print(f"   ⚠️ {flag}")
print()
print("🔍 Reasoning Chain:")
for step in TC_01_state_1.get("reasoning_chain", []):
    print(f"   → {step}")
print()
print("="*80)
print("✅ Credit Analyst Test Complete!")
print("="*80)


# Test Case 01 - Income Analyst

print("="*80)
print("TEST CASE 01: INCOME ANALYST")
print("="*80)
print()
print("📋 OBJECTIVE: Demonstrate the Income Analyst's DTI calculation and income verification")
print()

TC_01_state_2 = apply_delta(TC_01_state_1, asyncio.run(income_analyst_node(TC_01_state_1)))

print("="*80)
print("📊 INCOME ANALYST RESULTS")
print("="*80)
print()
print("📌 Case ID:", TC_01_state_2.get("case_id"))
print()
print("💵 INCOME ANALYSIS:")
print("-" * 80)
print(TC_01_state_2.get("income_analysis", "No analysis generated"))
print()
print("🔍 Reasoning Chain:")
for step in TC_01_state_2.get("reasoning_chain", []):
    if "Income" in step:
        print(f"   → {step}")
print()
print("="*80)
print("✅ Income Analyst Test Complete!")
print("="*80)


# Test Case 01 - Asset Analyst

print("="*80)
print("TEST CASE 01: ASSET ANALYST")
print("="*80)
print()
print("📋 OBJECTIVE: Demonstrate the Asset Analyst's fund verification and deposit analysis")
print()

TC_01_state_3 = apply_delta(TC_01_state_2, asyncio.run(asset_analyst_node(TC_01_state_2)))

print("="*80)
print("📊 ASSET ANALYST RESULTS")
print("="*80)
print()
print("📌 Case ID:", TC_01_state_3.get("case_id"))
print()
print("💰 ASSET ANALYSIS:")
print("-" * 80)
print(TC_01_state_3.get("asset_analysis", "No analysis generated"))
print()
print("🔍 Reasoning Chain:")
for step in TC_01_state_3.get("reasoning_chain", []):
    if "Asset" in step:
        print(f"   → {step}")
print()
print("="*80)
print("✅ Asset Analyst Test Complete!")
print("="*80)


# Test Case 01 - Collateral Analyst

print("="*80)
print("TEST CASE 01: COLLATERAL ANALYST")
print("="*80)
print()
print("📋 OBJECTIVE: Demonstrate the Collateral Analyst's property evaluation and LTV calculation")
print()

TC_01_state_4 = apply_delta(TC_01_state_3, asyncio.run(collateral_analyst_node(TC_01_state_3)))

print("="*80)
print("📊 COLLATERAL ANALYST RESULTS")
print("="*80)
print()
print("📌 Case ID:", TC_01_state_4.get("case_id"))
print()
print("🏠 COLLATERAL ANALYSIS:")
print("-" * 80)
print(TC_01_state_4.get("collateral_analysis", "No analysis generated"))
print()
print("🔍 Reasoning Chain:")
for step in TC_01_state_4.get("reasoning_chain", []):
    if "Collateral" in step:
        print(f"   → {step}")
print()
print("="*80)
print("✅ Collateral Analyst Test Complete!")
print("="*80)


# Test Case 01 - Critic A2A Round Trip

print("=" * 80)
print("TEST CASE 01: CRITIC AGENT VIA A2A")
print("=" * 80)
print()
print("📋 OBJECTIVE: Demonstrate the Critic Agent's A2A interface.")
print("   The graph node calls the Critic service over HTTP (A2A protocol).")
print("   The service runs critic_agent_node inside its own process context and returns")
print("   a structured verdict. The Critic judges the four analyses; it does not call MCP.")
print()

# TC_01_state_4 is created by the Collateral Analyst demo and holds all four analyses.
# If it does not exist, run the individual agent demo cells first.
TC_01_state_5 = apply_delta(TC_01_state_4, asyncio.run(critic_a2a_node(TC_01_state_4)))

print("=" * 80)
print("📊 CRITIC AGENT RESULTS (returned as an A2A artifact)")
print("=" * 80)
print()
print("📌 Case ID:", TC_01_state_5.get("case_id"))
print()
print("🔎 CRITIC REVIEW:")
print("-" * 80)
print(TC_01_state_5.get("critic_review", "No review generated"))
print()
print("📋 ANALYSES REVIEWED:")
for label, key in [("Credit", "credit_analysis"), ("Income", "income_analysis"),
                   ("Asset", "asset_analysis"), ("Collateral", "collateral_analysis")]:
    print(f"  • {label}: {'✅ Complete' if TC_01_state_5.get(key) else '❌ Missing'}")
print()
print("⚠️ Rework target:", TC_01_state_5.get("rework_target") or "None (verdict: pass)")
print("🚩 Bias flags:", len(TC_01_state_5.get("bias_flags", [])))
print()
print("⚠️ Key Risk Flags:")
for flag in TC_01_state_5.get("risk_flags", []) or ["None identified"]:
    print(f"  • {flag}")
print()
print("📋 Policy Violations:")
for v in TC_01_state_5.get("policy_violations", []) or ["None identified"]:
    print(f"  • {v}")
print()
print("=" * 80)
print("✅ A2A round trip complete: graph node → critic-analyst A2A service")
print("=" * 80)


# Test Case 01 - Decision Agent

print("="*80)
print("TEST CASE 01: DECISION AGENT")
print("="*80)
print()
print("📋 OBJECTIVE: Demonstrate the Decision Agent's final synthesis and decision-making")
print()

TC_01_state_6 = apply_delta(TC_01_state_5, asyncio.run(decision_agent_node(TC_01_state_5)))

print("="*80)
print("📊 FINAL DECISION AGENT RESULTS")
print("="*80)
print()
print("📌 Case ID:", TC_01_state_6.get("case_id"))
print()
print("⚖️ FINAL DECISION:")
print(f"   • Decision: {TC_01_state_6.get('final_decision', 'NOT SET')}")
print(f"   • Risk Score: {TC_01_state_6.get('risk_score', 'N/A')}/100")
print(f"   • Human Review Required: {'✅ Yes' if TC_01_state_6.get('human_review_required') else '❌ No'}")
print()
print("📋 DECISION MEMO:")
print("-" * 80)
print(TC_01_state_6.get("decision_memo", "No memo generated"))
print()
print("🔍 COMPLETE REASONING CHAIN:")
for i, step in enumerate(TC_01_state_6.get("reasoning_chain", []), 1):
    print(f"   {i}. {step}")
print()
print("="*80)
print("✅ All six agents tested individually!")
print("   Next: full workflow integration over A2A, with HITL and all three test cases.")
print("="*80)
