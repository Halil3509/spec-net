"""Live cross-layer SPEC-NET agent orchestrator shared by the FastAPI server and CLI."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from specnet.a2a.peer_agent import LogisticsCoordinatorAgent
from specnet.core.ascc import ASCCController, compute_tau_star
from specnet.core.security import SpeculativeMutationBlockedError, TokenBucketPolicer
from specnet.core.types import (
    ArchitectureMode,
    MCPHeaders,
    MCPPriority,
    StreamClass,
    TraceEvent,
)
from specnet.mcp.registry import MCPToolRegistry
from specnet.predictor.llm_backend import StreamingLLMClient
from specnet.predictor.pattern_predictor import SpeculativePrediction, SpeculativeToolPredictor
from specnet.transport.base import StreamHandle, TransportFabric

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


@dataclass
class AgentRunResult:
    """Structured summary of one live interactive agent turn."""

    prompt: str
    architecture: ArchitectureMode
    llm_output: str
    total_latency_ms: float
    saved_ms: float
    bytes_sent: int
    bytes_saved: int
    bytes_wasted: int
    speculative_hits: int
    speculative_misses: int
    ascc_throttled: int
    safety_blocked: int
    events: list[TraceEvent] = field(default_factory=list)


class SpecNetOrchestrator:
    """Coordinates LLM streaming, Layer-7 prediction, ASCC gating, MCP execution, and A2A SSE."""

    def __init__(
        self,
        *,
        transport: TransportFabric,
        registry: MCPToolRegistry,
        a2a_agent: LogisticsCoordinatorAgent,
        llm_client: StreamingLLMClient,
        ascc: ASCCController,
        policer: TokenBucketPolicer | None = None,
    ) -> None:
        self.transport = transport
        self.registry = registry
        self.a2a_agent = a2a_agent
        self.llm_client = llm_client
        self.ascc = ascc
        self.policer = policer or TokenBucketPolicer(rate_per_sec=30.0, capacity=60.0)

    async def run_prompt(
        self,
        prompt: str,
        *,
        on_event: EventCallback | None = None,
        tenant_id: str = "default",
    ) -> AgentRunResult:
        """Execute a full multi-tool agent turn with real cross-layer telemetry."""
        t_start = time.perf_counter()
        arch = self.transport.architecture
        predictor = SpeculativeToolPredictor()
        predictor.reset()

        events: list[TraceEvent] = []
        llm_tokens: list[str] = []

        total_saved_ms = 0.0
        total_bytes_sent = 0
        total_bytes_saved = 0
        total_bytes_wasted = 0
        spec_hits = 0
        spec_misses = 0
        ascc_throttled = 0
        safety_blocked = 0

        active_spec_handle: StreamHandle | None = None
        active_spec_task: asyncio.Task[tuple[dict[str, Any], float]] | None = None
        active_spec_pred: SpeculativePrediction | None = None
        last_predicted_tool: str | None = None

        async def emit(ev: TraceEvent) -> None:
            events.append(ev)
            if on_event is not None:
                await on_event("trace_event", ev.model_dump())

        async def _run_speculative_call(pred: SpeculativePrediction) -> tuple[dict[str, Any], float]:
            headers = MCPHeaders(
                mcp_name=pred.tool_name,
                mcp_priority=MCPPriority.SPECULATIVE,
                mcp_confidence=pred.confidence,
                mcp_idempotency_key=f"spec-{uuid.uuid4().hex[:8]}",
            )
            handle, xfer = await self.transport.send_stream(
                StreamClass.SPECULATIVE,
                pred.tool_name,
                payload_bytes=4096,
                is_speculative=True,
                headers=headers.to_http_headers(),
            )
            nonlocal active_spec_handle, total_bytes_sent
            active_spec_handle = handle
            total_bytes_sent += xfer.bytes_sent

            resp = await self.registry.invoke(
                request_id=f"spec-{uuid.uuid4().hex[:6]}",
                tool_name=pred.tool_name,
                arguments=pred.arguments,
                headers=headers,
                tenant_id=tenant_id,
            )
            sim_ms = float(resp.meta.get("simulated_exec_ms", 65.0)) + xfer.total_transport_ms
            return (resp.result or {}), sim_ms

        async def _maybe_launch_speculation(pred: SpeculativePrediction) -> None:
            nonlocal active_spec_task, active_spec_pred, ascc_throttled, safety_blocked, last_predicted_tool
            if arch in (ArchitectureMode.STATEFUL_MCP, ArchitectureMode.STATELESS_MCP):
                return
            if pred.tool_name == last_predicted_tool:
                return
            last_predicted_tool = pred.tool_name

            tool_entry = self.registry.get(pred.tool_name)
            if tool_entry is None:
                return

            await emit(
                TraceEvent(
                    event_type="PREDICTED",
                    stream_class=StreamClass.SPECULATIVE,
                    architecture=arch,
                    tool_name=pred.tool_name,
                    confidence=pred.confidence,
                    threshold=round(compute_tau_star(self.transport.conditions.rho, self.ascc.config), 4),
                    message=f"Predicted next tool '{pred.tool_name}' (c={pred.confidence:.2f}, via {pred.source})",
                )
            )

            # Mandatory Safety Gate check for mutating tools
            try:
                self.registry.safety_gate.validate(
                    tool_entry.metadata, MCPPriority.SPECULATIVE, tenant_id=tenant_id
                )
            except SpeculativeMutationBlockedError as exc:
                safety_blocked += 1
                await emit(
                    TraceEvent(
                        event_type="SAFETY_BLOCKED",
                        stream_class=StreamClass.SPECULATIVE,
                        architecture=arch,
                        tool_name=pred.tool_name,
                        confidence=pred.confidence,
                        message=f"SAFETY BLOCKED (MUTATING): {exc.reason}",
                    )
                )
                return

            # ASCC Smart Gate (only active in SPEC-NET; Naive Speculation bypasses it!)
            if arch == ArchitectureMode.SPEC_NET:
                decision = self.ascc.evaluate(
                    pred.confidence,
                    read_only=tool_entry.metadata.read_only,
                    idempotent=tool_entry.metadata.idempotent,
                    rho_override=self.transport.conditions.rho,
                )
                if not decision.admitted:
                    ascc_throttled += 1
                    await emit(
                        TraceEvent(
                            event_type="ASCC_THROTTLED",
                            stream_class=StreamClass.SPECULATIVE,
                            architecture=arch,
                            tool_name=pred.tool_name,
                            confidence=decision.confidence,
                            threshold=round(decision.threshold, 3),
                            message=(
                                f"THROTTLED BY ASCC: c={decision.confidence:.2f} < "
                                f"tau*(rho={decision.estimated_rho:.2f})={decision.threshold:.2f}"
                            ),
                        )
                    )
                    return

                await emit(
                    TraceEvent(
                        event_type="ASCC_ADMITTED",
                        stream_class=StreamClass.SPECULATIVE,
                        architecture=arch,
                        tool_name=pred.tool_name,
                        confidence=decision.confidence,
                        threshold=round(decision.threshold, 3),
                        message=(
                            f"ASCC ADMITTED on Class 2: c={decision.confidence:.2f} >= "
                            f"tau*={decision.threshold:.2f}"
                        ),
                    )
                )
            else:
                await emit(
                    TraceEvent(
                        event_type="NAIVE_SPEC_LAUNCHED",
                        stream_class=StreamClass.SPECULATIVE,
                        architecture=arch,
                        tool_name=pred.tool_name,
                        confidence=pred.confidence,
                        message=f"Naive Speculation launched '{pred.tool_name}' on shared HTTP/2-TCP stream (no ASCC)",
                    )
                )

            active_spec_pred = pred
            predictor.set_active_speculation(pred, stream_id=f"pending-{pred.tool_name}")
            active_spec_task = asyncio.create_task(_run_speculative_call(pred))

        async def _abort_active_speculation(reason: str, actual_tool: str) -> None:
            nonlocal active_spec_handle, active_spec_task, active_spec_pred
            nonlocal total_bytes_saved, total_bytes_wasted, spec_misses

            if active_spec_pred is None and active_spec_task is None:
                return

            spec_tool = active_spec_pred.tool_name if active_spec_pred else "unknown"
            spec_misses += 1

            if active_spec_task is not None and not active_spec_task.done():
                active_spec_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await active_spec_task

            handle = active_spec_handle or StreamHandle(
                stream_id=f"str-{uuid.uuid4().hex[:6]}",
                stream_class=StreamClass.SPECULATIVE,
                tool_name=spec_tool,
                payload_bytes=4096,
            )
            abort_res = await self.transport.reset_stream(handle)
            total_bytes_saved += abort_res.bytes_saved
            total_bytes_wasted += abort_res.bytes_wasted

            ev_type = "MISS_RESET_STREAM" if arch == ArchitectureMode.SPEC_NET else "MISS_TCP_DRAIN"
            action_msg = (
                f"MISS -> 0-RTT RESET_STREAM on '{spec_tool}' (saved {abort_res.bytes_saved} B)"
                if arch == ArchitectureMode.SPEC_NET
                else f"MISS -> HTTP/2-TCP HoL drain on '{spec_tool}' (wasted {abort_res.bytes_wasted} B)"
            )
            await emit(
                TraceEvent(
                    event_type=ev_type,
                    stream_class=StreamClass.SPECULATIVE,
                    architecture=arch,
                    tool_name=spec_tool,
                    bytes_sent=abort_res.bytes_sent,
                    bytes_saved=abort_res.bytes_saved,
                    bytes_wasted=abort_res.bytes_wasted,
                    message=f"{action_msg} | {reason}",
                    details={"actual_tool": actual_tool},
                )
            )
            active_spec_handle = None
            active_spec_task = None
            active_spec_pred = None

        # Stream LLM turn
        async for chunk in self.llm_client.stream_turn(prompt):
            if chunk.token:
                llm_tokens.append(chunk.token)
                if on_event is not None:
                    await on_event("token", {"token": chunk.token})

                pred, cancel_ev = predictor.observe_token(chunk.token)
                if cancel_ev is not None:
                    await _abort_active_speculation(cancel_ev.reason, cancel_ev.actual_tool)
                if pred is not None and active_spec_pred is None and pred.confidence >= 0.72:
                    await _maybe_launch_speculation(pred)

            if chunk.tool_call is not None:
                tc = chunk.tool_call
                is_hit, cancel_ev = predictor.check_authoritative_commit(tc.tool_name)

                if is_hit and active_spec_task is not None:
                    # Speculative HIT! Consume prefetched result
                    spec_hits += 1
                    try:
                        tool_result, saved_ms = await active_spec_task
                    except asyncio.CancelledError:
                        tool_result, saved_ms = {}, 0.0
                    saved_ms = round(saved_ms * 0.78, 1)
                    total_saved_ms += saved_ms
                    predictor.update_context(tool_result)
                    await emit(
                        TraceEvent(
                            event_type="SPECULATIVE_HIT",
                            stream_class=StreamClass.SPECULATIVE,
                            architecture=arch,
                            tool_name=tc.tool_name,
                            saved_ms=saved_ms,
                            message=f"HIT (SAVED {saved_ms:.0f} ms): '{tc.tool_name}' ready before LLM commit",
                            details={"result": tool_result},
                        )
                    )
                    active_spec_handle = None
                    active_spec_task = None
                    active_spec_pred = None
                else:
                    if cancel_ev is not None:
                        await _abort_active_speculation(cancel_ev.reason, tc.tool_name)

                    # Execute Authoritative MCP tool call on Class 0
                    self.policer.allow(tenant_id)
                    headers = MCPHeaders(
                        mcp_name=tc.tool_name,
                        mcp_priority=MCPPriority.AUTHORITATIVE,
                        mcp_confidence=1.0,
                        mcp_idempotency_key=f"auth-{uuid.uuid4().hex[:8]}",
                    )
                    _, xfer = await self.transport.send_stream(
                        StreamClass.AUTHORITATIVE,
                        tc.tool_name,
                        payload_bytes=4096,
                        is_speculative=False,
                        headers=headers.to_http_headers(),
                    )
                    total_bytes_sent += xfer.bytes_sent

                    resp = await self.registry.invoke(
                        request_id=f"auth-{uuid.uuid4().hex[:6]}",
                        tool_name=tc.tool_name,
                        arguments=tc.arguments,
                        headers=headers,
                        tenant_id=tenant_id,
                    )
                    tool_result = resp.result or {}
                    predictor.update_context(tool_result)
                    exec_ms = round(float(resp.meta.get("simulated_exec_ms", 55.0)) + xfer.total_transport_ms, 1)
                    await emit(
                        TraceEvent(
                            event_type="AUTHORITATIVE_CALL",
                            stream_class=StreamClass.AUTHORITATIVE,
                            architecture=arch,
                            tool_name=tc.tool_name,
                            latency_ms=exec_ms,
                            bytes_sent=xfer.bytes_sent,
                            message=(
                                f"Class 0 Authoritative '{tc.tool_name}' completed in {exec_ms:.1f} ms"
                                + (" [TCP HoL STALL]" if xfer.hol_blocked else "")
                            ),
                            details={"result": tool_result, "hol_blocked": xfer.hol_blocked},
                        )
                    )

                # Optional A2A v1.0 horizontal peer escalation on Class 1
                if tc.trigger_a2a:
                    oid = str(tc.arguments.get("order_id", "9012"))
                    async for a2a_ev in self.a2a_agent.stream_task_events(order_id=oid, step_delay_sec=0.05):
                        await emit(
                            TraceEvent(
                                event_type="A2A_SSE",
                                stream_class=StreamClass.A2A_PEER,
                                architecture=arch,
                                tool_name="LogisticsCoordinatorAgent",
                                latency_ms=a2a_ev.get("transportMs"),
                                message=f"Class 1 A2A [{a2a_ev['state']}]: {a2a_ev['message']}",
                                details=a2a_ev,
                            )
                        )
                else:
                    # Immediately trigger N-gram lookahead speculation for the next step
                    last_predicted_tool = None
                    next_preds = predictor.predict_after_tool(tc.tool_name)
                    if next_preds:
                        await _maybe_launch_speculation(next_preds[0])

        # Clean up any trailing unconsumed speculation at end of turn
        if active_spec_task is not None and not active_spec_task.done():
            active_spec_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await active_spec_task

        wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        result = AgentRunResult(
            prompt=prompt,
            architecture=arch,
            llm_output="".join(llm_tokens),
            total_latency_ms=wall_ms,
            saved_ms=round(total_saved_ms, 2),
            bytes_sent=total_bytes_sent,
            bytes_saved=total_bytes_saved,
            bytes_wasted=total_bytes_wasted,
            speculative_hits=spec_hits,
            speculative_misses=spec_misses,
            ascc_throttled=ascc_throttled,
            safety_blocked=safety_blocked,
            events=events,
        )
        if on_event is not None:
            await on_event(
                "agent_done",
                {
                    "total_latency_ms": result.total_latency_ms,
                    "saved_ms": result.saved_ms,
                    "speculative_hits": result.speculative_hits,
                    "speculative_misses": result.speculative_misses,
                    "ascc_throttled": result.ascc_throttled,
                    "safety_blocked": result.safety_blocked,
                    "bytes_saved": result.bytes_saved,
                    "bytes_wasted": result.bytes_wasted,
                },
            )
        return result
