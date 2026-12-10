"""Runs the full workflow on the three test applications with human review, scores it with DeepEval, then shuts down the local services.

Run from the repo root:  python -m examples.run_underwriting"""

import asyncio

from mortgage_underwriting.test_data import test_case_1, test_case_2, test_case_3
from mortgage_underwriting.critic_a2a import _a2a_http, a2a_clients
from mortgage_underwriting.graph import submit_human_review
from mortgage_underwriting.evaluation import (
    build_metrics,
    build_underwriting_test_case,
    print_decision_report,
    run_test_case,
    safe_measure,
)


# Test Case 1: Strong Applicant - run
test_case_1_config, test_case_1_metrics, test_case_1_dti, test_case_1_ltv = \
    asyncio.run(run_test_case(test_case_1, "APPROVED"))


# HUMAN REVIEW - TEST CASE 1 (interrupt -> resume)

# Reviewer inputs (shown as a Colab form). A clean file is approved automatically, so this
# case does not pause - the cell will report that no review was needed.
# OVERRIDE_JUSTIFICATION is required only when the reviewer's decision differs from the AI's.
HUMAN_DECISION = "APPROVED"
REVIEWER_ID = "senior_underwriter_01"
REVIEW_NOTES = "Strong credit, stable long-tenure W2 employment and ample post-closing reserves. No concerns."
OVERRIDE_JUSTIFICATION = ""

asyncio.run(submit_human_review("TEST CASE 1", test_case_1_config, HUMAN_DECISION, REVIEWER_ID,
                          REVIEW_NOTES, OVERRIDE_JUSTIFICATION))


# Test Case 1: decision report
print_decision_report(test_case_1, test_case_1_config,
                      test_case_1_metrics, test_case_1_dti, test_case_1_ltv)


# Test Case 2: Borderline Applicant - run
test_case_2_config, test_case_2_metrics, test_case_2_dti, test_case_2_ltv = \
    asyncio.run(run_test_case(test_case_2, "CONDITIONAL_APPROVAL"))


# HUMAN REVIEW - TEST CASE 2 (interrupt -> resume)

# Reviewer inputs (shown as a Colab form). This borderline file is a conditional approval, so the
# graph pauses here for sign-off. The reviewer below agrees with the AI, so no override is needed.
# OVERRIDE_JUSTIFICATION is required only when the reviewer's decision differs from the AI's.
HUMAN_DECISION = "CONDITIONAL_APPROVAL"
REVIEWER_ID = "senior_underwriter_01"
REVIEW_NOTES = "DTI sits in the policy 2.6 compensating-factor band without clearing it, and repairs plus documentation are outstanding. Approve subject to: minor repairs via holdback escrow under policy 4.2, condo project review under policy 4.6, and a letter of explanation for the recent late payment and the employment gap."
OVERRIDE_JUSTIFICATION = ""

asyncio.run(submit_human_review("TEST CASE 2", test_case_2_config, HUMAN_DECISION, REVIEWER_ID,
                          REVIEW_NOTES, OVERRIDE_JUSTIFICATION))


# Test Case 2: decision report
print_decision_report(test_case_2, test_case_2_config,
                      test_case_2_metrics, test_case_2_dti, test_case_2_ltv)


# Test Case 3: Weak Applicant - run
test_case_3_config, test_case_3_metrics, test_case_3_dti, test_case_3_ltv = \
    asyncio.run(run_test_case(test_case_3, "DENIED"))


# HUMAN REVIEW - TEST CASE 3 (interrupt -> resume)

# Reviewer inputs (shown as a Colab form). This file fails hard policy gates and is denied
# automatically, so this case does not pause - the cell will report that no review was needed.
# OVERRIDE_JUSTIFICATION is required only when the reviewer's decision differs from the AI's.
HUMAN_DECISION = "DENIED"
REVIEWER_ID = "senior_underwriter_01"
REVIEW_NOTES = "Credit score below the 620 minimum, bankruptcy discharged well inside its waiting period, an unsourced large deposit, liquid assets short of the cash needed to close, and structural repairs outstanding. Adverse-action notice required."
OVERRIDE_JUSTIFICATION = ""

asyncio.run(submit_human_review("TEST CASE 3", test_case_3_config, HUMAN_DECISION, REVIEWER_ID,
                          REVIEW_NOTES, OVERRIDE_JUSTIFICATION))


# Test Case 3: decision report
print_decision_report(test_case_3, test_case_3_config,
                      test_case_3_metrics, test_case_3_dti, test_case_3_ltv)


# Run DeepEval on All Three Test Cases

evaluation_runs = [
    ("Test Case 1", test_case_1, test_case_1_config),
    ("Test Case 2", test_case_2, test_case_2_config),
    ("Test Case 3", test_case_3, test_case_3_config),
]

# Metric names and thresholds, read once from the metric objects.
_metric_specs = build_metrics()
METRIC_NAMES = [m.__name__ for m in _metric_specs]
METRIC_THRESHOLDS = {m.__name__: m.threshold for m in _metric_specs}
evaluation_results = []

for label, case_data, case_config in evaluation_runs:
    eval_case = build_underwriting_test_case(case_data, case_config)
    ai_decision = eval_case.metadata["ai_decision"]
    human_decision = eval_case.metadata["human_decision"]

    print("=" * 80)
    print(f"📏 DEEPEVAL - {label.upper()}")
    print("=" * 80)
    print(f"AI Decision: {ai_decision}  |  "
          f"Human Decision: {human_decision or 'not reviewed'}  |  "
          f"MCP calls logged: {len(eval_case.tools_called)}")
    print("-" * 70)

    print()

    row = {"case": label, "ai_decision": ai_decision,
           "human_decision": human_decision}

    case_metrics_list = build_metrics()
    for metric in case_metrics_list:
        score, reason, errored = safe_measure(metric, eval_case)
        row[metric.__name__] = score
        if errored:
            print(f"⚠️ {metric.__name__}: ERROR (not a score)")
        else:
            passed = score >= metric.threshold
            print(f"{'✅' if passed else '❌'} {metric.__name__}: {score:.2f} "
                  f"(threshold {metric.threshold})")
        print(f"   Reason: {reason}")
        print()

    evaluation_results.append(row)

# Scorecard across all cases
print("=" * 80)
print("📊 EVALUATION SCORECARD")
print("=" * 80)
header = f"{'Case':<12} {'AI Decision':<22}"
header += "".join(f" {name[:18]:>18}" for name in METRIC_NAMES)
print(header)
print("-" * len(header))
for r in evaluation_results:
    row_text = f"{r['case']:<12} {str(r['ai_decision']):<22}"
    for name in METRIC_NAMES:
        value = r.get(name)
        row_text += f" {('ERROR' if value is None else f'{value:.2f}'):>18}"
    print(row_text)

# One overall verdict, so the scorecard ends in a pass/fail rather than a table to read
thresholds = METRIC_THRESHOLDS
failures = []
for r in evaluation_results:
    for name, threshold in thresholds.items():
        value = r.get(name)
        if value is None:
            failures.append(f"{r['case']}: {name} could not be measured")
        elif value < threshold:
            failures.append(f"{r['case']}: {name} {value:.2f} < threshold {threshold}")

print()
print("=" * 80)
if failures:
    print(f"🚦 OVERALL: ❌ FAIL - {len(failures)} check(s) below the bar")
    for item in failures:
        print(f"   • {item}")
else:
    print("🚦 OVERALL: ✅ PASS - all six DeepEval metrics met their thresholds")
print("=" * 80)


# Bar chart: the six metrics across all three cases
import matplotlib.pyplot as plt
import numpy as np

_cases = [r["case"] for r in evaluation_results]
_x = np.arange(len(METRIC_NAMES))
_width = 0.8 / max(len(_cases), 1)
_colors = ["#2e7d32", "#f9a825", "#c62828"]

fig, ax = plt.subplots(figsize=(12, 5))
for idx, r in enumerate(evaluation_results):
    scores = [(r.get(name) if r.get(name) is not None else 0) for name in METRIC_NAMES]
    ax.bar(_x + idx * _width, scores, _width,
           label=r["case"], color=_colors[idx % len(_colors)], edgecolor="white")

# Per-metric threshold markers
for j, name in enumerate(METRIC_NAMES):
    thr = METRIC_THRESHOLDS[name]
    ax.plot([_x[j] - _width/2, _x[j] + _width*(len(_cases)-0.5)], [thr, thr],
            color="#555", linestyle="--", linewidth=1)

ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.set_title("DeepEval Metrics by Test Case  (dashed line = pass threshold)")
ax.set_xticks(_x + _width * (len(_cases) - 1) / 2)
ax.set_xticklabels([n.replace(" ", "\n") for n in METRIC_NAMES], fontsize=9)
ax.legend(title="Test Case", loc="lower right")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()


# Shut down the MCP server and Critic A2A service

def stop_uvicorn(server, thread, label: str, timeout: float = 5.0) -> None:
    """Stop a background uvicorn server started by serve_in_thread()."""
    if server is None or thread is None or not thread.is_alive():
        return
    server.should_exit = True
    thread.join(timeout=timeout)
    if thread.is_alive():
        server.force_exit = True
        thread.join(timeout=timeout)
    status = "✅ Stopped" if not thread.is_alive() else "⚠️ Still running"
    print(f"{status}: {label}")


# Stop the Critic A2A service
stop_uvicorn(
    globals().get("_critic_a2a_server"),
    globals().get("_critic_a2a_thread"),
    "critic-analyst (A2A)",
)

# Stop the MCP tool server
stop_uvicorn(
    globals().get("_mcp_uvicorn"),
    globals().get("_mcp_thread"),
    "MCP tool server",
)

# Close the shared A2A HTTP client
if "_a2a_http" in globals() and _a2a_http:
    asyncio.run(_a2a_http.aclose())
    print("✅ Stopped: shared A2A HTTP client")

if "a2a_clients" in globals():
    a2a_clients.clear()

_critic_a2a_thread = None
_critic_a2a_server = None
_mcp_uvicorn = None
_mcp_thread = None

print()
print("✅ All services stopped. Restart the runtime to start fresh.")
