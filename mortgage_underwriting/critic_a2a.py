"""Exposes the critic as an Agent-to-Agent (A2A) service with an Agent Card, and the client node that calls it."""

import asyncio
import httpx
import json
import uuid
from a2a import types as a2a_types
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from starlette.applications import Starlette
from typing import Any, Dict

from .state import UnderwritingState
from .mcp_tools import serve_in_thread, wait_for_port
from .critic import critic_agent_node
from . import config  # noqa: F401  (loads API keys and runtime setup)


# Part F: Critic A2A Service Definition

CRITIC_A2A_HOST = "127.0.0.1"
CRITIC_A2A_PORT = 9105
A2A_JSON = "application/json"


def json_part(payload: Any) -> a2a_types.Part:
    """Build a JSON text part that declares its own media type."""
    part = a2a_types.Part()
    part.text = payload if isinstance(payload, str) else json.dumps(payload)
    part.media_type = A2A_JSON
    return part


class CriticAgentExecutor(AgentExecutor):
    """A2A entrypoint for the Critic: run the critic body and return a JSON artifact."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        # Move the task through the lifecycle: submitted -> working.
        if not context.current_task:
            await event_queue.enqueue_event(a2a_types.Task(
                id=context.task_id,
                context_id=context.context_id,
                status=a2a_types.TaskStatus(state=a2a_types.TaskState.TASK_STATE_SUBMITTED),
            ))
        await updater.start_work()

        try:
            payload = json.loads(context.get_user_input() or "{}")

            # =================================================================
            # =================================================================
            # The client (Part F, next cell) sends a JSON payload with EXACTLY these
            # keys: case_id, sanitized_data, credit_analysis, income_analysis,
            # asset_analysis, collateral_analysis, bias_flags.

            # 1. Rebuild the slice of workflow state the Critic needs from the A2A payload.
            #    Only sanitized data travels over A2A - the raw application never does.
            critic_state = {
                "case_id": payload.get("case_id"),
                "sanitized_data": payload.get("sanitized_data", {}),
                "credit_analysis": payload.get("credit_analysis"),
                "income_analysis": payload.get("income_analysis"),
                "asset_analysis": payload.get("asset_analysis"),
                "collateral_analysis": payload.get("collateral_analysis"),
                "bias_flags": payload.get("bias_flags", []),
                "reasoning_chain": [],
            }

            # 2. Run the Critic - the same node function defined above; this executor is
            #    only the A2A wrapper around it.
            result_delta = await critic_agent_node(critic_state)

            # 3. The response contract the client node reads (these key names are fixed).
            critic_result = {
                "review": result_delta["critic_review"],
                "risk_flags": result_delta["risk_flags"],
                "policy_violations": result_delta["policy_violations"],
                "verdict": result_delta["critic_verdict"],
                "rework_target": result_delta["rework_target"],
                "bias_flags": result_delta.get("bias_flags", []),
            }

            # Return the verdict as a JSON artifact and close the task: working -> completed.
            await updater.add_artifact([json_part(critic_result)], name="critic_review")
            await updater.complete()

        except Exception as exc:
            # Any failure becomes a FAILED task that carries the reason, so the client raises
            # a clear error instead of waiting on a task that will never complete.
            await updater.failed(message=updater.new_agent_message(
                [a2a_types.Part(text=f"{type(exc).__name__}: {exc}")]
            ))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel a running review (required by the AgentExecutor interface)."""
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()


def build_critic_agent_app() -> Starlette:
    """Build the Critic's ASGI app: the Agent Card route plus the JSON-RPC endpoint."""
    card = a2a_types.AgentCard(
        name="critic-analyst",
        description=("Independent peer reviewer for mortgage underwriting. Reviews the four "
                     "specialist analyses and returns a structured pass/fail verdict."),
        version="1.0.0",
        # Where and how the service is reached: JSON-RPC over HTTP at the root path.
        supported_interfaces=[a2a_types.AgentInterface(
            url=f"http://{CRITIC_A2A_HOST}:{CRITIC_A2A_PORT}/",
            protocol_binding="JSONRPC",
            protocol_version="1.0",
        )],
        capabilities=a2a_types.AgentCapabilities(streaming=False),
        default_input_modes=[A2A_JSON],
        default_output_modes=[A2A_JSON],
        # =================================================================
        # =================================================================
        # id="critic" is the key the Supervisor's client looks the service up by, and the
        # graph routes to the service through that same key.
        skills=[
            a2a_types.AgentSkill(
                id="critic",
                name="Underwriting analysis peer review",
                description=(
                    "Peer-reviews the credit, income, asset and collateral analyses of a "
                    "mortgage application for completeness, accuracy against the authoritative "
                    "figures, mutual consistency and policy compliance. Returns JSON with a "
                    "review, risk_flags, policy_violations, a pass/fail verdict and, on a "
                    "fail, the single specialist to rework."
                ),
                tags=["underwriting", "qa", "critic", "mortgage"],
                input_modes=[A2A_JSON],
                output_modes=[A2A_JSON],
            ),
        ],
    )
    handler = DefaultRequestHandler(
        agent_executor=CriticAgentExecutor(),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    return Starlette(routes=create_agent_card_routes(card)
                     + create_jsonrpc_routes(handler, rpc_url="/"))


# Expose the Critic card so the start cell and the discovery check can read it.
critic_agent_card_name = "critic-analyst"

print("✅ Critic A2A service defined - port", CRITIC_A2A_PORT)
print("   Agent Card: critic-analyst | Skill: critic")


# Start Critic A2A Server + Agent Card Check

_critic_a2a_thread = globals().get("_critic_a2a_thread")
_critic_a2a_server = globals().get("_critic_a2a_server")

if _critic_a2a_thread and _critic_a2a_thread.is_alive():
    print(f"ℹ️ critic-analyst already running on "
          f"http://{CRITIC_A2A_HOST}:{CRITIC_A2A_PORT} - reusing it")
else:
    critic_app = build_critic_agent_app()
    _critic_a2a_server, _critic_a2a_thread, crash = serve_in_thread(
        critic_app, CRITIC_A2A_HOST, CRITIC_A2A_PORT, "a2a-critic"
    )
    if not wait_for_port(CRITIC_A2A_HOST, CRITIC_A2A_PORT):
        raise RuntimeError(
            f"critic-analyst did not start on port {CRITIC_A2A_PORT} within 20s.\n"
            + crash.get("error", "No traceback captured.")
        )
    print(f"✅ critic-analyst is up on http://{CRITIC_A2A_HOST}:{CRITIC_A2A_PORT}")

# Discovery check: the Agent Card must advertise the critic skill
card_json = httpx.get(
    f"http://{CRITIC_A2A_HOST}:{CRITIC_A2A_PORT}/.well-known/agent-card.json",
    timeout=5,
).json()
assert card_json["name"] == "critic-analyst", f"Unexpected card name: {card_json['name']}"
assert card_json["skills"][0]["id"] == "critic", \
    f"Unexpected skill id: {card_json['skills'][0]['id']}"
print(f"✅ Agent Card published: '{card_json['name']}' with skill '{card_json['skills'][0]['id']}'")


# A2A Client + Critic Graph Node (A2A Client)

# One shared HTTP client for A2A; stored in globals so re-running this cell reuses the pool.
_a2a_http = globals().get("_a2a_http") or httpx.AsyncClient(timeout=300.0)

# Discover the Critic service via its Agent Card (the A2A way - no hard-coded endpoints).
_critic_base_url = f"http://{CRITIC_A2A_HOST}:{CRITIC_A2A_PORT}"
_resolver = A2ACardResolver(_a2a_http, base_url=_critic_base_url)
_critic_card = asyncio.run(_resolver.get_agent_card())
_factory = ClientFactory(ClientConfig(httpx_client=_a2a_http, streaming=False))

# One client keyed by skill id - matches how the Supervisor addresses the Critic.
a2a_clients: Dict[str, Any] = {}
for skill in _critic_card.skills:
    a2a_clients[skill.id] = _factory.create(_critic_card)
    print(f"✅ A2A client ready for '{_critic_card.name}' (skill '{skill.id}')")


async def send_a2a_json_message(skill_id: str, payload: dict, context_id: str) -> dict:
    """Send a JSON payload to the agent advertising skill_id; return its JSON artifact.

    The task's STATE decides success or failure, as the protocol intends.
    """
    if skill_id not in a2a_clients:
        raise KeyError(
            f"No A2A agent advertises skill '{skill_id}'. Discovered: {sorted(a2a_clients)}"
        )

    message = a2a_types.Message(
        role=a2a_types.Role.ROLE_USER,
        message_id=str(uuid.uuid4()),
        context_id=context_id,
    )
    message.parts.append(json_part(payload))

    request = a2a_types.SendMessageRequest(
        message=message,
        configuration=a2a_types.SendMessageConfiguration(accepted_output_modes=[A2A_JSON]),
    )

    def status_text(status) -> str:
        return " ".join(p.text for p in status.message.parts if p.HasField("text")) or "no detail"

    artifact_text = None
    async for response in a2a_clients[skill_id].send_message(request):
        # Artifacts may arrive on an artifact_update event or on the task itself
        if response.HasField("artifact_update"):
            for item in response.artifact_update.artifact.parts:
                if item.HasField("text"):
                    artifact_text = item.text

        if not response.HasField("task"):
            continue
        task = response.task

        if task.status.state == a2a_types.TaskState.TASK_STATE_FAILED:
            raise RuntimeError(f"A2A critic task FAILED: {status_text(task.status)}")
        if task.status.state == a2a_types.TaskState.TASK_STATE_CANCELED:
            raise RuntimeError("A2A critic task was CANCELED")
        if task.status.state != a2a_types.TaskState.TASK_STATE_COMPLETED:
            continue

        for artifact in task.artifacts:
            for item in artifact.parts:
                if item.HasField("text"):
                    artifact_text = item.text
        if artifact_text is not None:
            return json.loads(artifact_text)

    if artifact_text is not None:
        return json.loads(artifact_text)
    raise RuntimeError(f"A2A critic returned no artifact for context {context_id}")


async def critic_a2a_node(state: UnderwritingState) -> Dict[str, Any]:
    """Graph node: Supervisor calls the Critic service over A2A and merges the verdict.

    This node is the A2A CLIENT. The Critic Agent service (port 9105) is the SERVER.
    The Supervisor routes here; this node makes the A2A call and returns the state delta.
    The Supervisor then reads rework_target to decide: loop or proceed to decision.
    """
    case_id = state.get("case_id") or state["sanitized_data"].get("case_id")

    # =================================================================
    # =================================================================
    # 1. Build the request. Only the sanitized record and the four analyses cross the A2A
    #    boundary - exactly the keys the Critic service unpacks.
    payload = {
        "case_id": case_id,
        "sanitized_data": state["sanitized_data"],
        "credit_analysis": state.get("credit_analysis"),
        "income_analysis": state.get("income_analysis"),
        "asset_analysis": state.get("asset_analysis"),
        "collateral_analysis": state.get("collateral_analysis"),
        "bias_flags": state.get("bias_flags", []),
    }
    print("  ✓ Critic (A2A client): sending to critic-analyst service...")

    # 2. Call the service by its skill id. A fresh context id per call keeps a re-review
    #    after rework separate from the review that asked for it.
    result = await send_a2a_json_message(
        "critic", payload, context_id=f"{case_id}-critic-{uuid.uuid4().hex[:8]}"
    )

    verdict = result.get("verdict")
    rework_target = result.get("rework_target")
    verdict_line = f"Critic (A2A): verdict={verdict}, rework_target={rework_target}"
    print(f"  ✓ {verdict_line}")

    review = result.get("review") or "Critic returned no narrative review."
    # The audit trail states what the verdict means, so the peer review can be followed
    # without opening the review text.
    outcome = ("all four analyses are present and their headline figures match the authoritative "
               "figures; file released to the Decision Agent" if verdict == "pass"
               else f"the {rework_target} analysis needs rework")
    audit_steps = [f"{verdict_line} - peer review of the four analyses: {outcome}"]
    if verdict == "fail" and rework_target:
        # The Supervisor clears critic_review before a rework, so the feedback is also written
        # to the audit trail - rework_feedback() hands it to the specialist that must redo its work.
        audit_steps.append(f"Critic feedback for {rework_target}: {review}")

    # 3. Unpack the artifact into a state delta. The Supervisor reads rework_target next to
    #    decide between a rework and the Decision Agent. critic_review is never left empty,
    #    because the Supervisor treats an empty review as "not reviewed yet".
    return {
        "critic_review": review,
        "critic_verdict": verdict,
        "risk_flags": result.get("risk_flags", []),
        "policy_violations": result.get("policy_violations", []),
        "rework_target": rework_target,
        "bias_flags": result.get("bias_flags", []),   # only the Critic's own new flags
        "reasoning_chain": audit_steps,
    }

print("✅ critic_a2a_node ready - this is the A2A client node in the graph")
