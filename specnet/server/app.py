"""FastAPI server for SPEC-NET: Stateless MCP, A2A SSE, WebSocket telemetry, and Web UI."""

from __future__ import annotations

import asyncio
import csv
import io
import uuid
from collections import deque
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from specnet import __version__
from specnet.a2a.peer_agent import LogisticsCoordinatorAgent
from specnet.core.ascc import ASCCController, compute_tau_star
from specnet.core.security import (
    AgentCardSigner,
    ReadOnlySafetyGate,
    SpeculativeMutationBlockedError,
    TokenBucketPolicer,
)
from specnet.core.types import (
    ArchitectureMode,
    LLMBackendMode,
    MCPHeaders,
    MCPPriority,
    MCPRequest,
    NetworkConditions,
    TelemetrySnapshot,
    TraceEvent,
)
from specnet.mcp.demo_tools import create_demo_registry
from specnet.predictor.llm_backend import LLMBackendConfig, StreamingLLMClient
from specnet.server.orchestrator import SpecNetOrchestrator
from specnet.sim.paper_benchmark import ARCH_ORDER, run_paper_benchmark
from specnet.transport.base import TransportFabric
from specnet.transport.emulator import EmulatedTransportFabric
from specnet.transport.quic_real import RealQUICTransportFabric, is_aioquic_available

STATIC_DIR = Path(__file__).parent / "static"


class ConfigUpdateRequest(BaseModel):
    architecture: ArchitectureMode | None = None
    rho: float | None = Field(default=None, ge=0.10, le=0.95)
    loss_rate: float | None = Field(default=None, ge=0.0, le=0.05)
    base_rtt_ms: float | None = Field(default=None, ge=2.0, le=200.0)
    llm_mode: LLMBackendMode | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None


class AgentRunRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    tenant_id: str = "default"


class BenchmarkRunRequest(BaseModel):
    seed: int = 20261214
    trials: int = Field(default=500, ge=100, le=10000)
    rho: float = Field(default=0.72, ge=0.10, le=0.95)
    loss_rate: float = Field(default=0.008, ge=0.0, le=0.05)
    base_rtt_ms: float = Field(default=22.0, ge=2.0, le=200.0)


class A2ATaskRequest(BaseModel):
    order_id: str = "9012"
    reason: str = "delayed_at_hub"


class _TelemetryHub:
    """Manages active WebSocket subscribers and broadcasts live SPEC-NET telemetry."""

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, msg_type: str, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        message = {"type": msg_type, "data": payload}
        stale: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_json(message)
            except Exception:  # noqa: BLE001
                stale.append(ws)
        for ws in stale:
            self._clients.discard(ws)


def create_app(transport_mode: str = "emulator") -> FastAPI:
    """Create and wire the FastAPI SPEC-NET application."""
    api = FastAPI(
        title="SPEC-NET Control Plane & Interactive Testbed",
        version=__version__,
        description="Speculation-Aware Cross-Layer Transport and Scheduling for Stateless MCP and A2A",
    )

    conditions = NetworkConditions()
    ascc = ASCCController(initial_rho=conditions.rho)
    safety_gate = ReadOnlySafetyGate()
    policer = TokenBucketPolicer(rate_per_sec=30.0, capacity=60.0)
    signer = AgentCardSigner()

    transport: TransportFabric
    if transport_mode == "real-quic":
        transport = RealQUICTransportFabric(conditions=conditions)
    else:
        transport = EmulatedTransportFabric(
            architecture=ArchitectureMode.SPEC_NET,
            conditions=conditions,
            ascc=ascc,
        )

    registry = create_demo_registry(safety_gate=safety_gate)
    a2a_agent = LogisticsCoordinatorAgent(signer=signer, transport=transport)
    llm_client = StreamingLLMClient(LLMBackendConfig())
    orchestrator = SpecNetOrchestrator(
        transport=transport,
        registry=registry,
        a2a_agent=a2a_agent,
        llm_client=llm_client,
        ascc=ascc,
        policer=policer,
    )
    hub = _TelemetryHub()
    recent_events: deque[TraceEvent] = deque(maxlen=40)

    def compute_live_snapshot() -> TelemetrySnapshot:
        """Compute live KPI snapshot from the real discrete-event transport model (never hardcoded)."""
        cond = transport.conditions
        arch = transport.architecture
        mini = run_paper_benchmark(
            seed=20261214,
            trials=350,
            rho=cond.rho,
            loss_rate=cond.loss_rate,
            base_rtt_ms=cond.base_rtt_ms,
            ascc_config=ascc.config,
        )
        summary = mini.summaries[arch.value]
        hol_blocked = (
            bool(getattr(transport, "last_hol_blocked", False))
            if arch != ArchitectureMode.SPEC_NET
            else False
        )
        return TelemetrySnapshot(
            architecture=arch,
            rho=cond.rho,
            estimated_rho=round(ascc.estimated_rho, 4),
            loss_rate=cond.loss_rate,
            base_rtt_ms=cond.base_rtt_ms,
            tau_star=round(compute_tau_star(cond.rho, ascc.config), 4),
            mean_latency_ms=summary.mean_ms,
            p99_latency_ms=summary.p99_ms,
            wasted_bw_pct=summary.wasted_bw_pct,
            active_streams=transport.active_stream_counts(),
            hol_blocked=hol_blocked,
            recent_events=list(recent_events)[-12:],
        )

    if STATIC_DIR.exists():
        api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @api.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @api.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "architecture": transport.architecture.value,
            "transport_mode": transport_mode,
            "aioquic_available": is_aioquic_available(),
            "llm_mode": llm_client.config.mode.value,
            "tools_registered": len(registry.list_tools()),
        }

    @api.get("/api/state")
    async def get_state() -> dict[str, Any]:
        snap = compute_live_snapshot()
        return {
            "telemetry": snap.model_dump(),
            "llm": {
                "mode": llm_client.config.mode.value,
                "base_url": llm_client.config.base_url,
                "model": llm_client.config.model,
            },
            "tools": [t.model_dump() for t in registry.list_tools()],
        }

    @api.post("/api/config")
    async def update_config(req: ConfigUpdateRequest) -> dict[str, Any]:
        new_cond = NetworkConditions(
            rho=req.rho if req.rho is not None else transport.conditions.rho,
            loss_rate=req.loss_rate if req.loss_rate is not None else transport.conditions.loss_rate,
            base_rtt_ms=req.base_rtt_ms if req.base_rtt_ms is not None else transport.conditions.base_rtt_ms,
        )
        transport.configure(architecture=req.architecture, conditions=new_cond)
        ascc.reset(new_cond.rho)

        if any(
            x is not None
            for x in (req.llm_mode, req.llm_base_url, req.llm_model, req.llm_api_key)
        ):
            cfg = LLMBackendConfig(
                mode=req.llm_mode or llm_client.config.mode,
                base_url=req.llm_base_url if req.llm_base_url is not None else llm_client.config.base_url,
                model=req.llm_model if req.llm_model is not None else llm_client.config.model,
                api_key=req.llm_api_key if req.llm_api_key is not None else llm_client.config.api_key,
                token_delay_sec=llm_client.config.token_delay_sec,
            )
            llm_client.configure(cfg)

        snap = compute_live_snapshot()
        await hub.broadcast("telemetry", snap.model_dump())
        return {"ok": True, "telemetry": snap.model_dump()}

    @api.get("/.well-known/agent-card.json")
    async def well_known_agent_card() -> dict[str, Any]:
        return a2a_agent.get_agent_card()

    @api.post("/mcp")
    async def mcp_endpoint(
        payload: MCPRequest,
        mcp_method: Annotated[str, Header(alias="Mcp-Method")] = "tools/call",
        mcp_name: Annotated[str | None, Header(alias="Mcp-Name")] = None,
        mcp_priority: Annotated[MCPPriority, Header(alias="Mcp-Priority")] = MCPPriority.AUTHORITATIVE,
        mcp_confidence: Annotated[float, Header(alias="Mcp-Confidence")] = 1.0,
        mcp_idempotency_key: Annotated[str | None, Header(alias="Mcp-Idempotency-Key")] = None,
        x_tenant_id: Annotated[str, Header(alias="X-Tenant-Id")] = "default",
    ) -> JSONResponse:
        """Stateless MCP (2026-07-28) Streamable HTTP endpoint enforcing SPEC-NET headers & gates."""
        tool_name = mcp_name or str(payload.params.get("name", ""))
        if not tool_name:
            raise HTTPException(status_code=400, detail="Missing Mcp-Name header or params.name")

        if mcp_priority == MCPPriority.AUTHORITATIVE and not policer.allow(x_tenant_id):
            raise HTTPException(
                status_code=429,
                detail="Class 0 token-bucket rate limit exceeded (priority spoofing protection).",
            )

        headers = MCPHeaders(
            mcp_method=mcp_method,
            mcp_name=tool_name,
            mcp_priority=mcp_priority,
            mcp_confidence=max(0.0, min(1.0, mcp_confidence)),
            mcp_idempotency_key=mcp_idempotency_key or f"req-{uuid.uuid4().hex[:8]}",
        )

        # ASCC check for speculative calls in SPEC-NET mode
        if (
            mcp_priority == MCPPriority.SPECULATIVE
            and transport.architecture == ArchitectureMode.SPEC_NET
        ):
            tool_entry = registry.get(tool_name)
            if tool_entry is not None and tool_entry.metadata.read_only and tool_entry.metadata.idempotent:
                decision = ascc.evaluate(
                    headers.mcp_confidence,
                    read_only=True,
                    idempotent=True,
                    rho_override=transport.conditions.rho,
                )
                if not decision.admitted:
                    return JSONResponse(
                        status_code=202,
                        content={
                            "jsonrpc": "2.0",
                            "id": payload.id,
                            "result": None,
                            "meta": {
                                "status": "THROTTLED_BY_ASCC",
                                "decision": decision.model_dump(),
                            },
                        },
                    )

        try:
            arguments = payload.params.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            resp = await registry.invoke(
                request_id=payload.id,
                tool_name=tool_name,
                arguments=arguments,
                headers=headers,
                tenant_id=x_tenant_id,
                simulate_delay=False,
            )
            return JSONResponse(status_code=200, content=resp.model_dump())
        except SpeculativeMutationBlockedError as exc:
            return JSONResponse(
                status_code=403,
                content={
                    "jsonrpc": "2.0",
                    "id": payload.id,
                    "error": {
                        "code": 403,
                        "type": "SpeculativeMutationBlocked",
                        "message": str(exc),
                    },
                },
            )

    @api.post("/a2a/tasks")
    async def a2a_tasks_endpoint(req: A2ATaskRequest) -> StreamingResponse:
        """A2A v1.0 horizontal peer task SSE endpoint routed on QUIC Class 1."""
        return StreamingResponse(
            a2a_agent.stream_sse(order_id=req.order_id, reason=req.reason),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-SPEC-NET-Stream-Class": "1"},
        )

    @api.post("/api/agent/run")
    async def run_agent(req: AgentRunRequest) -> dict[str, Any]:
        async def _on_event(ev_type: str, payload: dict[str, Any]) -> None:
            if ev_type == "trace_event":
                recent_events.append(TraceEvent(**payload))
            await hub.broadcast(ev_type, payload)

        result = await orchestrator.run_prompt(
            req.prompt,
            on_event=_on_event,
            tenant_id=req.tenant_id,
        )
        snap = compute_live_snapshot()
        await hub.broadcast("telemetry", snap.model_dump())
        return {
            "prompt": result.prompt,
            "architecture": result.architecture.value,
            "llm_output": result.llm_output,
            "total_latency_ms": result.total_latency_ms,
            "saved_ms": result.saved_ms,
            "bytes_sent": result.bytes_sent,
            "bytes_saved": result.bytes_saved,
            "bytes_wasted": result.bytes_wasted,
            "speculative_hits": result.speculative_hits,
            "speculative_misses": result.speculative_misses,
            "ascc_throttled": result.ascc_throttled,
            "safety_blocked": result.safety_blocked,
            "events": [e.model_dump() for e in result.events],
            "telemetry": snap.model_dump(),
        }

    @api.post("/api/benchmark/run")
    async def run_benchmark_endpoint(req: BenchmarkRunRequest) -> dict[str, Any]:
        report = await asyncio.to_thread(
            run_paper_benchmark,
            seed=req.seed,
            trials=req.trials,
            rho=req.rho,
            loss_rate=req.loss_rate,
            base_rtt_ms=req.base_rtt_ms,
            ascc_config=ascc.config,
        )
        return report.to_dict()

    @api.post("/api/benchmark/export/csv")
    async def export_benchmark_csv(req: BenchmarkRunRequest) -> PlainTextResponse:
        report = await asyncio.to_thread(
            run_paper_benchmark,
            seed=req.seed,
            trials=req.trials,
            rho=req.rho,
            loss_rate=req.loss_rate,
            base_rtt_ms=req.base_rtt_ms,
            ascc_config=ascc.config,
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "architecture",
                "label",
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "wasted_bw_pct",
                "spec_admission_rate",
                "spec_hit_rate",
            ]
        )
        for arch in ARCH_ORDER:
            s = report.summaries[arch.value]
            writer.writerow(
                [
                    s.architecture,
                    s.label,
                    s.mean_ms,
                    s.p50_ms,
                    s.p95_ms,
                    s.p99_ms,
                    s.wasted_bw_pct,
                    s.spec_admission_rate,
                    s.spec_hit_rate,
                ]
            )
        return PlainTextResponse(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=specnet_benchmark.csv"},
        )

    @api.websocket("/ws/telemetry")
    async def websocket_telemetry(ws: WebSocket) -> None:
        await hub.connect(ws)
        try:
            snap = compute_live_snapshot()
            await ws.send_json({"type": "telemetry", "data": snap.model_dump()})
            while True:
                # Keep connection alive and respond to client pings with fresh snapshot
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_json({"type": "telemetry", "data": compute_live_snapshot().model_dump()})
        except WebSocketDisconnect:
            hub.disconnect(ws)
        except Exception:  # noqa: BLE001
            hub.disconnect(ws)

    return api


app = create_app()
