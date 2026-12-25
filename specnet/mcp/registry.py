"""Stateless MCP (2026-07-28) tool registry with Read-Only Idempotency Safety Gate."""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from specnet.core.security import ReadOnlySafetyGate
from specnet.core.types import MCPHeaders, MCPPriority, MCPResponse, MCPToolMetadata

ToolHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]]


@dataclass(slots=True)
class RegisteredTool:
    """Registered MCP tool with schema metadata and executable handler."""

    metadata: MCPToolMetadata
    handler: ToolHandler


class MCPToolRegistry:
    """Stateless MCP tool registry (zero session pinning, idempotency-key safe)."""

    def __init__(self, safety_gate: ReadOnlySafetyGate | None = None) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self.safety_gate = safety_gate or ReadOnlySafetyGate()
        self._idempotency_cache: dict[str, dict[str, Any]] = {}
        self._rng = random.Random(20261214)

    def register(self, metadata: MCPToolMetadata, handler: ToolHandler) -> None:
        self._tools[metadata.name] = RegisteredTool(metadata=metadata, handler=handler)

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def list_tools(self) -> list[MCPToolMetadata]:
        return [entry.metadata for entry in self._tools.values()]

    async def invoke(
        self,
        *,
        request_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        headers: MCPHeaders,
        tenant_id: str = "default",
        simulate_delay: bool = True,
        delay_scale: float = 0.25,
    ) -> MCPResponse:
        """Execute a Stateless MCP tool call with mandatory safety-gate and idempotency checks."""
        entry = self._tools.get(tool_name)
        if entry is None:
            return MCPResponse(
                id=request_id,
                error={"code": -32601, "message": f"Unknown MCP tool: {tool_name}"},
            )

        # Mandatory Safety Gate: reject speculative execution of mutating/non-idempotent tools
        self.safety_gate.validate(entry.metadata, headers.mcp_priority, tenant_id=tenant_id)

        # Idempotency-key deduplication prevents duplicate side effects on retries
        idem_key = headers.mcp_idempotency_key
        if idem_key in self._idempotency_cache and headers.mcp_priority == MCPPriority.AUTHORITATIVE:
            return MCPResponse(
                id=request_id,
                result=self._idempotency_cache[idem_key],
                meta={"idempotent_replay": True, "tool": tool_name},
            )

        t0 = time.perf_counter()
        if simulate_delay:
            lo, hi = entry.metadata.simulated_exec_ms
            sim_ms = self._rng.uniform(lo, hi)
            if delay_scale > 0:
                await asyncio.sleep(min(0.15, (sim_ms / 1000.0) * delay_scale))
        else:
            sim_ms = 0.0

        res = entry.handler(arguments)
        if asyncio.iscoroutine(res):
            result_data = await res
        else:
            result_data = res

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if headers.mcp_priority == MCPPriority.AUTHORITATIVE:
            self._idempotency_cache[idem_key] = result_data

        return MCPResponse(
            id=request_id,
            result=result_data,
            meta={
                "tool": tool_name,
                "priority": headers.mcp_priority.value,
                "read_only": entry.metadata.read_only,
                "idempotent": entry.metadata.idempotent,
                "simulated_exec_ms": round(sim_ms, 2),
                "wall_ms": round(elapsed_ms, 2),
            },
        )
