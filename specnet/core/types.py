"""Pydantic v2 data models for SPEC-NET cross-layer framing, telemetry, and control."""

from __future__ import annotations

import time
from enum import IntEnum, StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ArchitectureMode(StrEnum):
    """Selectable transport/scheduling architectures compared in SPEC-NET."""

    SPEC_NET = "spec_net"
    NAIVE_SPECULATION = "naive_speculation"
    STATELESS_MCP = "stateless_mcp"
    STATEFUL_MCP = "stateful_mcp"


class StreamClass(IntEnum):
    """Three-class QUIC/HTTP3 stream isolation hierarchy."""

    AUTHORITATIVE = 0  # Class 0: Strict Priority (Authoritative Stateless MCP)
    A2A_PEER = 1  # Class 1: Weighted Fair Queueing (A2A v1.0 SSE peer tasks)
    SPECULATIVE = 2  # Class 2: Scavenger (Read-only Speculative MCP, 0-RTT abortable)


class MCPPriority(StrEnum):
    """Wire-visible Mcp-Priority header values."""

    AUTHORITATIVE = "authoritative"
    SPECULATIVE = "speculative"


class LLMBackendMode(StrEnum):
    """Dual-mode runtime LLM backends."""

    MOCK = "mock"
    OLLAMA = "ollama"
    OPENAI = "openai"


class MCPHeaders(BaseModel):
    """Layer-7 wire-visible headers for Stateless MCP (2026-07-28) + SPEC-NET."""

    mcp_method: str = Field(default="tools/call")
    mcp_name: str
    mcp_priority: MCPPriority = Field(default=MCPPriority.AUTHORITATIVE)
    mcp_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    mcp_idempotency_key: str

    def to_http_headers(self) -> dict[str, str]:
        """Serialize to canonical HTTP/3 header dictionary (no Mcp-Session-Id)."""
        return {
            "Content-Type": "application/json",
            "Mcp-Method": self.mcp_method,
            "Mcp-Name": self.mcp_name,
            "Mcp-Priority": self.mcp_priority.value,
            "Mcp-Confidence": f"{self.mcp_confidence:.4f}",
            "Mcp-Idempotency-Key": self.mcp_idempotency_key,
        }


class MCPToolMetadata(BaseModel):
    """Schema metadata required by the SPEC-NET Read-Only Idempotency Safety Gate."""

    name: str
    description: str
    read_only: bool
    idempotent: bool
    simulated_exec_ms: tuple[float, float] = (28.0, 62.0)
    parameters_schema: dict[str, Any] = Field(default_factory=dict)


class MCPRequest(BaseModel):
    """Stateless MCP JSON-RPC 2.0 request payload."""

    jsonrpc: str = "2.0"
    id: str
    method: str = "tools/call"
    params: dict[str, Any] = Field(default_factory=dict)


class MCPResponse(BaseModel):
    """Stateless MCP JSON-RPC 2.0 response payload."""

    jsonrpc: str = "2.0"
    id: str
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class NetworkConditions(BaseModel):
    """Live impairment controls for the transport fabric."""

    rho: float = Field(default=0.72, ge=0.10, le=0.95)
    loss_rate: float = Field(default=0.008, ge=0.0, le=0.05)
    base_rtt_ms: float = Field(default=22.0, ge=2.0, le=200.0)


class ASCCDecision(BaseModel):
    """Output of the Adaptive Speculation-Congestion Control admission check."""

    admitted: bool
    confidence: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    estimated_rho: float = Field(ge=0.0, le=1.0)
    expected_utility: float
    reason: str


class TraceEvent(BaseModel):
    """Cross-layer event emitted during live agent runs or transport activity."""

    timestamp_ms: float = Field(default_factory=lambda: time.time() * 1000.0)
    event_type: str
    stream_class: StreamClass = StreamClass.AUTHORITATIVE
    architecture: ArchitectureMode = ArchitectureMode.SPEC_NET
    tool_name: str | None = None
    confidence: float | None = None
    threshold: float | None = None
    latency_ms: float | None = None
    saved_ms: float | None = None
    bytes_sent: int = 0
    bytes_saved: int = 0
    bytes_wasted: int = 0
    message: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class TelemetrySnapshot(BaseModel):
    """Live telemetry state broadcast to WebSocket clients."""

    timestamp_ms: float = Field(default_factory=lambda: time.time() * 1000.0)
    architecture: ArchitectureMode = ArchitectureMode.SPEC_NET
    rho: float = 0.72
    estimated_rho: float = 0.72
    loss_rate: float = 0.008
    base_rtt_ms: float = 22.0
    tau_star: float = 0.46
    mean_latency_ms: float = 205.0
    p99_latency_ms: float = 348.0
    wasted_bw_pct: float = 1.2
    active_streams: dict[str, int] = Field(
        default_factory=lambda: {"class_0": 0, "class_1": 0, "class_2": 0}
    )
    hol_blocked: bool = False
    recent_events: list[TraceEvent] = Field(default_factory=list)


class SecurityAuditEvent(BaseModel):
    """Audit record for safety gate rejections, token-bucket drops, or A2A auth failures."""

    timestamp_ms: float = Field(default_factory=lambda: time.time() * 1000.0)
    action: str
    tool_name: str
    tenant_id: str = "default"
    reason: str
    blocked: bool = True
