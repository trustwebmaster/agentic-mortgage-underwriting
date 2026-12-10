# 🏦 Agentic Mortgage Underwriting System

A **multi-agent AI system** that underwrites mortgage applications the way a senior underwriting team would: specialist agents analyse each part of the file, a supervisor plans and routes the work, a critic peer-reviews it, and a decision agent issues an auditable verdict, with a human underwriter in the loop for borderline cases.

> Built as part of the **Johns Hopkins University Certificate Program in Agentic AI**
> (course: *Designing and Building Advanced Agentic AI Systems*).

**Stack:** LangGraph · Model Context Protocol (MCP) · Agent-to-Agent (A2A) · RAG (ChromaDB) · Human-in-the-Loop · DeepEval · OpenAI `gpt-4o-mini`

---

## 🧠 Architecture

| Role | Job |
|---|---|
| **Supervisor (LLM planner)** | Builds an ordered plan, routes to each specialist, drives the rework loop (max 3 revisions) and releases the file to the Decision Agent |
| **Credit Analyst** | Reviews credit history and derogatory items against the credit policy |
| **Income Analyst** | Verifies employment stability and computes the debt-to-income (DTI) ratio from tool output |
| **Asset Analyst** | Confirms funds to close, reserve adequacy and large deposits |
| **Collateral Analyst** | Assesses property value, loan-to-value (LTV) and condition against the collateral policy |
| **Critic Agent** (served over **A2A**) | Peer-reviews every analysis and sends weak work back for rework |
| **Decision Agent** | Combines the four analyses and the Critic's verdict into a risk score, a decision and an audit-ready credit memo |

| Layer | Technology | Role |
|---|---|---|
| Orchestration | **LangGraph** | Supervisor routing, shared state, checkpointing, rework loop |
| Agent-to-Agent | **A2A** | The supervisor calls the Critic as a separate agent service (Agent Card, `critic` skill) |
| Tools | **MCP** | Specialists call calculators and RAG policy retrieval on one shared MCP tool server |
| Human oversight | LangGraph `interrupt()` / `Command` | A conditional approval pauses for a senior underwriter's decision |
| Evaluation | **DeepEval** | Task Completion, Tool Correctness, Argument Correctness, Step Efficiency, Plan Quality, Plan Adherence |

## 🔒 Responsible AI
- **PII sanitisation** before any applicant data reaches an LLM
- **Bias detection** checks on decisions
- **Grounded reasoning:** every analysis cites retrieved underwriting policy (RAG)
- **Human-in-the-loop** review for conditional approvals

## 🚀 Running it
1. Open `agentic-mortgage-underwriting.ipynb` in Google Colab or Jupyter.
2. Install dependencies: `pip install -r requirements.txt`, then restart the runtime.
3. Provide your credentials as Colab secrets (`API_KEY`, `OPENAI_API_BASE`) or adapt the config cell to read `config.json` (see `config.example.json`).
4. Run the cells in order. The policy documents and test applicant data used in the course are **not included** in this repo.

## 📚 What I learned
Splitting underwriting across narrow specialist agents made every analysis more focused, testable and repairable than a single do-everything agent. Putting a critic in the loop and a human at the decision point is what turns an LLM demo into a system you can audit.

---
*Author: [Trust Musikiri](https://www.linkedin.com/in/trust-musikiri-a85336183/) · AI Engineer*
