"""Test-case runner, decision report and the DeepEval agentic metrics harness."""

import json
import os
import time
import uuid
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from typing import List

from .calculators import case_metrics, rate_credit, rate_dti, rate_ltv
from .mcp_tools import MCP_CALL_LOG
from .specialists import build_graph_input, llm
from .graph import graph
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Reusable Test-Case Runner
# One function streams any test case through the graph with full step-by-step output, and a
# second prints its decision report. Every case below is driven by these two functions, so the
# three runs share identical logic and differ only in their data.

async def run_test_case(test_case: dict, expected_label: str):
    """Stream one application through the compiled graph with detailed, step-by-step output.

    Returns (config, metrics, dti, ltv). If the case is a CONDITIONAL_APPROVAL it will pause at
    the human_review interrupt; submit the decision in the HUMAN REVIEW cell, then print the report.
    """
    case_id = test_case["case_id"]
    print("=" * 80)
    print(f"{test_case['name'].upper()} - CASE {case_id}  (Expected: {expected_label})")
    print("=" * 80)

    # Unique thread per run: MemorySaver stores checkpoints (and pending interrupts) per thread_id.
    config = {
        "configurable": {"thread_id": f"{case_id}_{uuid.uuid4().hex[:8]}"},
        "recursion_limit": 50,
    }
    MCP_CALL_LOG[case_id] = []

    # PII is sanitized BEFORE the graph is invoked, so no checkpoint ever holds the raw record.
    # case_metrics is the single source of every headline figure used by agents, report and DeepEval.
    inputs = build_graph_input(test_case)
    metrics = case_metrics(inputs["sanitized_data"])
    dti, ltv = metrics["back_end_dti"], metrics["ltv"]

    # --- Key underwriting figures (computed once) ---
    print("\nKEY FIGURES")
    print("-" * 70)
    print(f"  Credit Score: {test_case['credit_score']} ({rate_credit(test_case['credit_score'])})")
    print(f"  Qualifying Income: ${metrics['qualifying_income']:,.0f}/mo   "
          f"Proposed PITI: ${metrics['piti']:,.0f}/mo")
    print(f"  Back-End DTI: {dti:.1f}% ({rate_dti(dti)})   Front-End: {metrics['front_end_ratio']:.1f}%")
    print(f"  LTV: {ltv:.1f}% ({rate_ltv(ltv)}) against ${metrics['ltv_basis']:,.0f}")
    if metrics['post_closing_liquid'] < 0:
        print(f"  Post-Closing Reserves: NONE - ${abs(metrics['post_closing_liquid']):,.0f} short of cash to close")
    else:
        print(f"  Post-Closing Reserves: {metrics['reserve_months']:.1f} months "
              f"(policy 3.1 requires {metrics['required_reserve_months']})")
    print(f"  DTI exception test: {metrics['dti_exception']}")

    # --- PII protection (before vs after) ---
    print("\nPII PROTECTION")
    print("-" * 70)
    sanitized = inputs["sanitized_data"]
    print(f"  Name    {test_case['name']!r:<28} -> {sanitized['name']!r}")
    print(f"  SSN     {test_case['ssn']!r:<28} -> {sanitized['ssn']!r}")
    print(f"  Phone   {test_case['phone']!r:<28} -> {sanitized['phone']!r}")

    # --- Stream the workflow ---
    print("\nWORKFLOW EXECUTION")
    print("-" * 70)
    last_node = None
    async for event in graph.astream(inputs, config):
        for node_name, node_output in event.items():
            if node_name in ("__start__",):
                continue
            if node_name == "__interrupt__":
                review = node_output[0].value
                print("\n" + "=" * 80)
                print("PAUSED - HUMAN REVIEW REQUIRED")
                print("=" * 80)
                print(f"  AI Decision: {review['ai_decision']}  |  Risk Score: {review['risk_score']}/100")
                for reason in review["review_reasons"]:
                    print(f"  - {reason}")
                print("  Submit your decision in the HUMAN REVIEW cell below.")
                continue
            if node_name == "initialize":
                print("  [initialize] workflow state seeded (PII already sanitized)")
                last_node = node_name
                continue
            if node_name == "supervisor":
                if last_node in ("credit", "income", "asset", "collateral", "critic"):
                    print(f"  [{last_node} → supervisor] routing back")
                last_node = node_name
                continue
            if node_name in ("credit", "income", "asset", "collateral"):
                analysis = node_output.get(f"{node_name}_analysis", "")
                snippet = analysis.replace("**", "").strip().split("\n")[0][:150]
                print(f"  [{node_name}] {snippet}")
            elif node_name == "critic":
                review = (node_output.get("critic_review") or "").replace("**", "").strip()
                print(f"  [critic] {review.split(chr(10))[0][:150]}")
            elif node_name == "decision":
                print(f"  [decision] {node_output.get('final_decision')} "
                      f"(risk {node_output.get('risk_score')}/100)")
            last_node = node_name

    state = graph.get_state(config)
    paused = bool(state.next)
    print("\n" + "-" * 70)
    print(f"  Status: {'PAUSED for human review' if paused else 'COMPLETE'}  |  "
          f"Decision: {state.values.get('final_decision', 'PENDING')}")
    return config, metrics, dti, ltv


def print_decision_report(test_case: dict, config: dict, metrics: dict, dti: float, ltv: float):
    """Print the final decision report for a completed (post-review) test case."""
    state = graph.get_state(config)
    if state.next:
        raise RuntimeError("Case is still paused - submit the human review cell above first.")
    v = state.values

    ai_rec = v.get("ai_decision") or v.get("final_decision", "PENDING")
    human_decision = v.get("human_decision") or "NOT REVIEWED"
    human_comments = v.get("human_notes") or "No human review was required."
    final_outcome = v.get("final_decision", "PENDING")

    print("=" * 80)
    print(f"FINAL DECISION REPORT - {test_case['name']} ({test_case['case_id']})")
    print("=" * 80)
    print(f"\nAI ANALYSIS")
    print("-" * 70)
    print(f"  Credit {test_case['credit_score']} | DTI {dti:.1f}% | LTV {ltv:.1f}% | "
          f"Reserves {metrics['reserve_months']:.1f}mo | Risk {v.get('risk_score','N/A')}/100")
    print(f"  AI Recommendation: {ai_rec}")

    print(f"\nSENIOR UNDERWRITER REVIEW")
    print("-" * 70)
    print(f"  Human Decision: {human_decision}")
    print(f"  Comments: {human_comments}")
    if v.get("human_override"):
        print(f"  ! Override of AI ({ai_rec}) - justification: {v.get('override_justification')}")
    elif v.get("human_review_completed"):
        print("  Reviewer agreed with the AI recommendation - no exception recorded.")

    print(f"\nFINAL OUTCOME: {final_outcome}")
    print("-" * 70)
    banner = {"APPROVED": "APPROVED - proceeds to closing under standard terms",
              "DENIED": "DENIED - adverse-action notice issued",
              "CONDITIONAL_APPROVAL": "CONDITIONAL - approved subject to the listed conditions"}
    print(f"  {banner.get(final_outcome, final_outcome)}")

    print(f"\nCOMPLIANCE & AUDIT")
    print("-" * 70)
    print(f"  Bias flags: {len(v.get('bias_flags', []))} | "
          f"Policy violations: {len(v.get('policy_violations', []))} | "
          f"PII sanitized before any LLM/A2A call")

    # AI-written executive summary
    summary_prompt = (
        "Write a concise, professional 3-5 sentence executive summary for this mortgage decision.\n"
        f"Case {test_case['case_id']} | Loan ${test_case['loan']['amount']:,.0f} | "
        f"Credit {test_case['credit_score']} | DTI {dti:.1f}% | LTV {ltv:.1f}% | "
        f"Risk {v.get('risk_score','N/A')}/100\n"
        f"AI recommendation: {ai_rec} | Human decision: {human_decision} | Final: {final_outcome}\n"
        f"Reviewer comments: {human_comments}\n"
        "State the final decision, the key metrics, and the rationale. No preamble."
    )
    resp = llm.invoke([
        SystemMessage(content="You are a senior mortgage underwriting executive."),
        HumanMessage(content=summary_prompt),
    ])
    print(f"\nEXECUTIVE SUMMARY")
    print("-" * 70)
    print(resp.content.strip())
    print("=" * 80)


print("✅ run_test_case() and print_decision_report() ready - the three cases below reuse them")


# DeepEval Setup - Agentic Metric Suite

os.environ["CONFIDENT_TRACE_VERBOSE"] = "0"
os.environ["CONFIDENT_TRACE_FLUSH"] = "0"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"

from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.metrics import (
    ToolCorrectnessMetric, ArgumentCorrectnessMetric, TaskCompletionMetric,
    StepEfficiencyMetric, PlanQualityMetric, PlanAdherenceMetric,
)


class LangChainJudgeWrapper(DeepEvalBaseLLM):
    """Adapter so DeepEval can use our LangChain ChatOpenAI as the judge model.

    DeepEval calls generate(prompt, schema=SomeModel) when structured output is needed.
    """

    def __init__(self, chat_model: ChatOpenAI):
        self.chat_model = chat_model

    def load_model(self):
        return self.chat_model

    # =========================================================================
    # =========================================================================
    # DeepEval calls generate(prompt, schema=SomeModel) when it needs structured
    # output (e.g. a Pydantic verdict model), and generate(prompt) with schema=None
    # when it just wants plain text back. Implement both generate() and its async
    # twin a_generate() the same way:
    # If schema is not None: call self.chat_model.with_structured_output(schema)
    #     and .invoke(prompt) (or .ainvoke(prompt) for the async version); return
    #     that result directly (it will already be an instance of schema).
    # Otherwise: call self.chat_model.invoke(prompt) (or .ainvoke(prompt)) and
    #     return its .content (the plain text).
    #    the same LangChain model used everywhere else in this notebook.
    # =========================================================================
    def generate(self, prompt: str, schema=None):
        if schema is not None:
            try:
                # Structured output: the result is already an instance of `schema`.
                return self.chat_model.with_structured_output(schema).invoke(prompt)
            except Exception:
                # If the endpoint cannot enforce this particular schema, fall through to plain
                # text - DeepEval then parses the JSON in the reply itself.
                pass
        return self.chat_model.invoke(prompt).content

    async def a_generate(self, prompt: str, schema=None):
        if schema is not None:
            try:
                return await self.chat_model.with_structured_output(schema).ainvoke(prompt)
            except Exception:
                pass
        return (await self.chat_model.ainvoke(prompt)).content

    def get_model_name(self) -> str:
        return self.chat_model.model_name


deepeval_judge_model = LangChainJudgeWrapper(llm)

# Gold tool sets: what a complete run MUST have called per specialist.
# Used by Tool Correctness expected_tools and the plain-Python coverage check.
EXPECTED_TOOLS_BY_AGENT = {
    "credit":     ["retrieve_policies", "check_credit_score_policy"],
    "income":     ["retrieve_policies", "calculate_dti_ratio",
                   "calculate_housing_expense_ratio", "calculate_total_debt_obligations"],
    "asset":      ["retrieve_policies", "calculate_reserves", "check_large_deposits"],
    "collateral": ["retrieve_policies", "calculate_ltv_ratio"],
}
ALL_EXPECTED_TOOLS = sorted({t for tools in EXPECTED_TOOLS_BY_AGENT.values() for t in tools})
CALCULATOR_TOOLS = [t for t in ALL_EXPECTED_TOOLS if t != "retrieve_policies"]


def expected_tool_calls(app: dict) -> List[ToolCall]:
    """Build the gold ToolCall set with authoritative arguments from case_metrics.

    Every calculator ToolCall carries a (non-None) input_parameters dict so DeepEval can grade
    Argument Correctness against authoritative expected arguments. retrieve_policies uses an empty
    dict because its query is free text - its argument is not graded for exact match.
    """
    m = case_metrics(app)
    debts = app.get("debts", {})
    deposits = app.get("assets", {}).get("recent_deposits", [])
    args_by_tool = {
        "check_credit_score_policy": {"credit_score": app.get("credit_score")},
        "calculate_dti_ratio": {"monthly_debt": round(m["existing_debt"], 2),
                                "monthly_income": round(m["qualifying_income"], 2)},
        "calculate_housing_expense_ratio": {"monthly_payment": round(m["piti"], 2),
                                            "monthly_income": round(m["qualifying_income"], 2)},
        "calculate_total_debt_obligations": {"debts": debts,
                                             "proposed_payment": round(m["piti"], 2)},
        "calculate_reserves": {"liquid_assets": round(m["liquid_assets"], 2),
                               "monthly_payment": round(m["piti"], 2)},
        "calculate_ltv_ratio": {"loan_amount": round(m["loan_amount"], 2),
                                "property_value": round(m["ltv_basis"], 2)},
        "check_large_deposits": {"deposits": deposits,
                                 "monthly_income": round(m["qualifying_income"], 2)},
        "retrieve_policies": {},
    }
    return [ToolCall(name=t, input_parameters=args_by_tool.get(t, {}))
            for t in ALL_EXPECTED_TOOLS]


def build_metrics():
    """Create the six retained DeepEval metrics for each case."""
    common = {"model": deepeval_judge_model, "async_mode": False,
              "verbose_mode": False}
    # =================================================================
    # =================================================================
    # =========================================================================
    # The task the run is judged against, stated explicitly. Left to infer it from the trace,
    # the judge reads the goal as "produce an approval" and marks a correct denial as an
    # unfinished task.
    task = ("Underwrite the mortgage application end to end: analyse credit, income, assets and "
            "collateral against the written policy using the calculation tools, have the four "
            "analyses peer-reviewed, and issue a final decision with a risk score and an "
            "auditable credit memo. APPROVED, CONDITIONAL_APPROVAL and DENIED are all valid "
            "final decisions - denying a file that fails policy completes the task correctly.")

    # Pass marks. 0.7 for the two checks with a clear right answer (was the task completed;
    # were the gold tools called). 0.5 - DeepEval's default - for the four that depend on how
    # the judge reads arguments, efficiency and the plan: the judge is the same small model as
    # the agents, and the efficiency and adherence prompts are adversarial by design ("assign
    # the lowest justifiable score").
    return [
        # Trace-based: did the run finish the underwriting task it was given?
        TaskCompletionMetric(threshold=0.7, task=task, **common),
        # Deterministic: were the gold tools (expected_tools) actually called?
        ToolCorrectnessMetric(threshold=0.7, **common),
        # Judge-based: were the arguments of each tool call right for this applicant?
        ArgumentCorrectnessMetric(threshold=0.5, **common),
        # Trace-based: did the run avoid unnecessary steps?
        StepEfficiencyMetric(threshold=0.5, **common),
        # Trace-based: was the Supervisor's plan complete, ordered and specific?
        PlanQualityMetric(threshold=0.5, **common),
        # Trace-based: did the routing and tool calls follow that plan?
        PlanAdherenceMetric(threshold=0.5, **common),
    ]



def build_underwriting_test_case(test_case: dict, config: dict) -> LLMTestCase:
    """Build a DeepEval LLMTestCase from the sealed graph state.

    tool_trace (set by run_specialist on every dynamic tool call) is the primary source of
    tool-call records. MCP_CALL_LOG is kept only as a fallback.
    """
    values = graph.get_state(config).values
    app = values["sanitized_data"]
    case_id = app.get("case_id")
    ai_decision = values.get("ai_decision") or values.get("final_decision")

    # Input: PII-free applicant scenario
    scenario = {
        "case_id": case_id,
        "credit_score": app.get("credit_score"),
        "credit_history": app.get("credit_history"),
        "employment": {k: v for k, v in app.get("employment", {}).items()
                       if k != "employment_history"},
        "debts": app.get("debts"),
        "assets": app.get("assets"),
        "loan": app.get("loan"),
        "property": app.get("property"),
    }
    input_text = "Underwrite this mortgage application:\n" + json.dumps(scenario, indent=2)

    # Actual output: decision + risk score + memo + audit trail
    actual_output = (
        f"AI DECISION: {ai_decision}\n"
        f"RISK SCORE: {values.get('risk_score')}/100\n\n"
        f"CREDIT MEMO:\n{values.get('decision_memo', '')}\n\n"
        "AUDIT TRAIL:\n"
        + "\n".join(f"- {s}" for s in values.get("reasoning_chain", []))
    )

    # Build ToolCall objects from tool_trace (dynamic specialist calls); fall back to
    # MCP_CALL_LOG for any records not already captured there.
    trace_entries = values.get("tool_trace", [])
    log_entries = MCP_CALL_LOG.get(case_id, [])
    trace_keys = {(e["tool"], json.dumps(e["args"], sort_keys=True, default=str))
                  for e in trace_entries}
    extra_log = [e for e in log_entries
                 if (e["tool"], json.dumps(e.get("args", {}), sort_keys=True, default=str))
                 not in trace_keys]

    tools_called = [
        ToolCall(name=e["tool"],
                 input_parameters=e.get("args", {}) or {},
                 output=(e.get("result") or e.get("output", ""))[:300])
        for e in (trace_entries + extra_log)
    ]

    # Expected tools with authoritative arguments (gradable Tool + Argument Correctness)
    expected_tools = expected_tool_calls(app)

    # The six trace-based metrics consume this explicit execution artifact.
    trace_for_eval = {
        "task": "Complete mortgage underwriting and produce a final decision.",
        "outcome": actual_output,
        "supervisor_plan": values.get("supervisor_plan") or "",
        "plan_history": values.get("plan_history", []),
        "reasoning_chain": values.get("reasoning_chain", []),
        "tool_trace": trace_entries + extra_log,
        "final_decision": ai_decision,
    }

    case = LLMTestCase(
        name=f"underwriting-{case_id}",
        input=input_text,
        actual_output=actual_output,
        expected_output="A completed underwriting decision with an auditable rationale.",
        tools_called=tools_called,
        expected_tools=expected_tools,
        metadata={"ai_decision": ai_decision,
                  "human_decision": values.get("human_decision")},
    )
    case._trace_dict = trace_for_eval
    return case


def safe_measure(metric, case, max_retries=3):
    """Run a metric with retries for transient API errors.

    Returns (score, reason, errored).
    """
    delay = 2
    for attempt in range(1, max_retries + 1):
        try:
            metric.measure(case, _show_indicator=False)
            return metric.score, metric.reason, False
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            transient = any(s in text for s in
                            ["RateLimitError", "429", "Rate limit", "Timeout"])
            if transient and attempt < max_retries:
                print(f"   Retry {attempt}/{max_retries} after {delay}s")
                time.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            return None, f"Metric could not run: {text[:200]}", True


print("✅ DeepEval ready - judge model:", deepeval_judge_model.get_model_name())
print("   Six metrics: Task Completion, Tool Correctness, Argument Correctness,")
print("                 Step Efficiency, Plan Quality, Plan Adherence")
