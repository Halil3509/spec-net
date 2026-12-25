"""Dual-mode streaming LLM backend: Local Calibrated Mock LLM + Ollama/OpenAI-compatible client."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from specnet.core.types import LLMBackendMode


@dataclass(slots=True)
class LLMBackendConfig:
    """Configuration for the dual-mode LLM runtime."""

    mode: LLMBackendMode = LLMBackendMode.MOCK
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen2.5:1.5b"
    api_key: str = ""
    token_delay_sec: float = 0.028


@dataclass(slots=True)
class LLMToolCall:
    """Committed authoritative tool call emitted by the LLM."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    trigger_a2a: bool = False


@dataclass(slots=True)
class LLMStreamChunk:
    """Single streaming chunk emitted by the LLM backend."""

    token: str = ""
    tool_call: LLMToolCall | None = None
    done: bool = False


class StreamingLLMClient:
    """Streams tokens and tool calls from either the Local Mock LLM or Ollama/OpenAI-compatible API."""

    def __init__(self, config: LLMBackendConfig | None = None) -> None:
        self.config = config or LLMBackendConfig()

    def configure(self, config: LLMBackendConfig) -> None:
        self.config = config

    async def stream_turn(self, prompt: str) -> AsyncIterator[LLMStreamChunk]:
        """Stream reasoning tokens and authoritative tool calls for a user prompt."""
        if self.config.mode == LLMBackendMode.MOCK:
            async for chunk in self._stream_mock(prompt):
                yield chunk
            return

        try:
            async for chunk in self._stream_openai_compatible(prompt):
                yield chunk
        except Exception as exc:  # noqa: BLE001
            # Graceful fallback notice if Ollama / OpenAI endpoint is unreachable
            notice = (
                f"[Backend '{self.config.mode.value}' at {self.config.base_url} unavailable: {exc}. "
                "Falling back to Local Calibrated Mock LLM.]\n\n"
            )
            yield LLMStreamChunk(token=notice)
            async for chunk in self._stream_mock(prompt):
                yield chunk

    async def _stream_mock(self, prompt: str) -> AsyncIterator[LLMStreamChunk]:
        """Calibrated local streaming engine with authentic multi-tool & safety-gate trajectories."""
        lower = prompt.lower()
        order_match = re.search(r"#?(\d{4})", prompt)
        order_id = order_match.group(1) if order_match else ("9012" if "9012" in lower or "delay" in lower else "4821")

        if "refund" in lower or "cancel" in lower:
            script = [
                f"Checking order #{order_id} details before evaluating refund eligibility. ",
                "First I will call lookup_order to inspect the order total and status. ",
            ]
            for phrase in script:
                for tok in phrase.split(" "):
                    yield LLMStreamChunk(token=tok + " ")
                    if self.config.token_delay_sec > 0:
                        await asyncio.sleep(self.config.token_delay_sec)
            yield LLMStreamChunk(
                tool_call=LLMToolCall(tool_name="lookup_order", arguments={"order_id": order_id})
            )

            script2 = [
                f"Order #{order_id} is eligible. Now invoking issue_refund authoritatively "
                "because monetary mutations must never execute speculatively. "
            ]
            for phrase in script2:
                for tok in phrase.split(" "):
                    yield LLMStreamChunk(token=tok + " ")
                    if self.config.token_delay_sec > 0:
                        await asyncio.sleep(self.config.token_delay_sec)
            yield LLMStreamChunk(
                tool_call=LLMToolCall(
                    tool_name="issue_refund",
                    arguments={"order_id": order_id, "amount": 1999.00},
                )
            )
            yield LLMStreamChunk(
                token=f"\n\nCompleted: Refund for order #{order_id} issued authoritatively after safety-gate enforcement.",
                done=True,
            )
            return

        if "delay" in lower or "a2a" in lower or "escalat" in lower or order_id == "9012":
            script = [
                f"Investigating delayed order #{order_id}. ",
                "Calling lookup_order to identify the stalled warehouse and SKU. ",
            ]
            for phrase in script:
                for tok in phrase.split(" "):
                    yield LLMStreamChunk(token=tok + " ")
                    if self.config.token_delay_sec > 0:
                        await asyncio.sleep(self.config.token_delay_sec)
            yield LLMStreamChunk(
                tool_call=LLMToolCall(tool_name="lookup_order", arguments={"order_id": order_id})
            )

            # Here predictor speculates query_inventory_db, but LLM pivots to get_customer_tier
            # (demonstrates real divergence detection + 0-RTT RESET_STREAM preemption!)
            script2 = [
                "Wait — before checking warehouse stock, this is an Enterprise SLA escalation. ",
                "Let me check get_customer_tier first and trigger A2A logistics coordination. ",
            ]
            for phrase in script2:
                for tok in phrase.split(" "):
                    yield LLMStreamChunk(token=tok + " ")
                    if self.config.token_delay_sec > 0:
                        await asyncio.sleep(self.config.token_delay_sec)
            yield LLMStreamChunk(
                tool_call=LLMToolCall(
                    tool_name="get_customer_tier",
                    arguments={"customer_id": "cust-104"},
                    trigger_a2a=True,
                )
            )
            yield LLMStreamChunk(
                token=(
                    f"\n\nCompleted: Escalated delayed order #{order_id} via signed A2A Class 1 stream "
                    "to LogisticsCoordinatorAgent (alternate warehouse WH-WEST-01, 24h ETA)."
                ),
                done=True,
            )
            return

        # Default: Inventory + Shipping ETA workflow (high-confidence speculative hit trajectory)
        script = [
            f"Looking up order #{order_id} to retrieve its SKU, warehouse, and destination. ",
            "Invoking lookup_order now. ",
        ]
        for phrase in script:
            for tok in phrase.split(" "):
                yield LLMStreamChunk(token=tok + " ")
                if self.config.token_delay_sec > 0:
                    await asyncio.sleep(self.config.token_delay_sec)
        yield LLMStreamChunk(
            tool_call=LLMToolCall(tool_name="lookup_order", arguments={"order_id": order_id})
        )

        script2 = [
            "Now I need to verify stock levels via query_inventory_db for WH-EAST-02. ",
        ]
        for phrase in script2:
            for tok in phrase.split(" "):
                yield LLMStreamChunk(token=tok + " ")
                if self.config.token_delay_sec > 0:
                    await asyncio.sleep(self.config.token_delay_sec)
        yield LLMStreamChunk(
            tool_call=LLMToolCall(
                tool_name="query_inventory_db",
                arguments={"sku": "GPU-NV-RTX5090", "warehouse_id": "WH-EAST-02"},
            )
        )

        script3 = [
            "Finally checking carrier transit window via check_shipping_eta to Boston, MA. ",
        ]
        for phrase in script3:
            for tok in phrase.split(" "):
                yield LLMStreamChunk(token=tok + " ")
                if self.config.token_delay_sec > 0:
                    await asyncio.sleep(self.config.token_delay_sec)
        yield LLMStreamChunk(
            tool_call=LLMToolCall(
                tool_name="check_shipping_eta",
                arguments={"warehouse_id": "WH-EAST-02", "destination": "Boston, MA"},
            )
        )
        yield LLMStreamChunk(
            token=(
                f"\n\nCompleted: Order #{order_id} (GPU-NV-RTX5090) has 14 units in stock at WH-EAST-02 "
                "with an estimated 18-hour delivery via AeroFreight Express."
            ),
            done=True,
        )

    async def _stream_openai_compatible(self, prompt: str) -> AsyncIterator[LLMStreamChunk]:
        """Stream from Ollama (`http://localhost:11434/v1`) or any OpenAI-compatible API."""
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        system_prompt = (
            "You are an operations agent with MCP tools: lookup_order, query_inventory_db, "
            "check_shipping_eta, get_customer_tier, issue_refund, reroute_shipment. "
            "Briefly explain your reasoning and name the exact tools you will call."
        )
        payload: dict[str, Any] = {
            "model": self.config.model,
            "stream": True,
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        }

        accumulated = ""
        emitted_tools: set[str] = set()
        known_tools = [
            "lookup_order",
            "query_inventory_db",
            "check_shipping_eta",
            "get_customer_tier",
            "issue_refund",
            "reroute_shipment",
        ]

        async with httpx.AsyncClient(timeout=20.0) as client, client.stream(
            "POST", url, headers=headers, json=payload
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:].strip()
                if raw == "[DONE]":
                    break
                data = json.loads(raw)
                delta = data.get("choices", [{}])[0].get("delta", {})
                tok = delta.get("content") or ""
                if tok:
                    accumulated += tok
                    yield LLMStreamChunk(token=tok)
                    for tname in known_tools:
                        if tname in accumulated and tname not in emitted_tools:
                            emitted_tools.add(tname)
                            yield LLMStreamChunk(
                                tool_call=LLMToolCall(tool_name=tname, arguments={"order_id": "4821"})
                            )
        yield LLMStreamChunk(done=True)
