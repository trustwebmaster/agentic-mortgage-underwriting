# 🏦 Agentic Mortgage Underwriting System

A **multi-agent AI system** that underwrites mortgage applications the way a senior underwriting team would: specialist agents analyse each part of the file, a supervisor plans and routes the work, a critic peer-reviews it, and a decision agent issues an auditable verdict, with a human underwriter in the loop for borderline cases.

> Built as part of the **Johns Hopkins University Certificate Program in Agentic AI**
> (course: *Designing and Building Advanced Agentic AI Systems*).

**Stack:** LangGraph · Model Context Protocol (MCP) · Agent-to-Agent (A2A) · RAG (ChromaDB) · Human-in-the-Loop · DeepEval · OpenAI `gpt-4o-mini`

---

## 🧠 Architecture

![Layered architecture: loan application, PII and bias guard, LLM, LangGraph supervisor with four specialist agents, MCP tool server and decision agent, with an A2A critic, policy RAG, DeepEval and human review beside them](docs/architecture.png)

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

## 📁 Project structure
```
mortgage_underwriting/
├── config.py        # runtime setup + API keys (config.json or env vars)
├── state.py         # UnderwritingState schema shared by every node
├── calculators.py   # DTI, LTV, reserves, housing ratio, credit policy, deposits, total debt
├── pii.py           # PII masking + bias-signal checks
├── policy_rag.py    # section-aware policy chunking, ChromaDB store, retrieval
├── test_data.py     # loads the test applications
├── mcp_tools.py     # serves calculators + policy retrieval over MCP, connects the client
├── specialists.py   # credit, income, asset and collateral analyst agents
├── critic.py        # policy pre-screen + LLM peer review
├── critic_a2a.py    # critic exposed as an A2A service (Agent Card) + client node
├── decision.py      # risk score, decision band, credit memo
├── supervisor.py    # LLM planner/router with a capped rework loop
├── human_review.py  # human-in-the-loop via LangGraph interrupt()
├── graph.py         # graph assembly, checkpointing, review submission helpers
└── evaluation.py    # test-case runner, decision report, DeepEval metrics
examples/
├── agent_walkthrough.py   # each tool and agent run step by step on one application
└── run_underwriting.py    # full workflow on 3 applications + DeepEval scoring
agentic-mortgage-underwriting.ipynb   # full notebook with outputs
```

## 🚀 Running it
1. `pip install -r requirements.txt`
2. Copy `config.example.json` to `config.json` and add your OpenAI key (or set `OPENAI_API_KEY`). **Never commit `config.json`.**
3. Put `underwriting_policies.pdf` and `mortgage_test_cases.json` (not included) in the repo root.
4. Run `python -m examples.run_underwriting`, or `python -m examples.agent_walkthrough` to step through each agent.

Or open the notebook in Colab/Jupyter and run the cells in order. The modules hold the same code, organised by function.

## 📚 What I learned
Splitting underwriting across narrow specialist agents made every analysis more focused, testable and repairable than a single do-everything agent. Putting a critic in the loop and a human at the decision point is what turns an LLM demo into a system you can audit.

---
*Author: [Trust Musikiri](https://www.linkedin.com/in/trust-musikiri-a85336183/) · AI Engineer*
