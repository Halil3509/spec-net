"""Async SSE A2A v1.0 Peer Agent (LogisticsCoordinatorAgent) routed on QUIC Class 1."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from specnet.a2a.agent_card import build_signed_agent_card
from specnet.core.security import AgentCardSigner
from specnet.core.types import StreamClass
from specnet.transport.base import TransportFabric


class LogisticsCoordinatorAgent:
    """Horizontal A2A peer agent emitting SSE task progress events on QUIC Class 1."""

    def __init__(
        self,
        signer: AgentCardSigner | None = None,
        transport: TransportFabric | None = None,
        base_url: str = "http://localhost:8000",
    ) -> None:
        self.signer = signer or AgentCardSigner()
        self.transport = transport
        self.base_url = base_url
        self._signed_card = build_signed_agent_card(self.signer, base_url=base_url)

    def get_agent_card(self) -> dict[str, Any]:
        return dict(self._signed_card)

    def verify_card(self, card: dict[str, Any] | None = None) -> bool:
        return self.signer.verify_card(card or self._signed_card)

    async def stream_task_events(
        self,
        *,
        order_id: str = "9012",
        reason: str = "delayed_at_hub",
        step_delay_sec: float = 0.08,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield structured A2A v1.0 task lifecycle states on QUIC Class 1."""
        if not self.verify_card():
            raise PermissionError("A2A Agent Card cryptographic signature verification failed.")

        task_id = f"a2a-task-{uuid.uuid4().hex[:8]}"
        stages = [
            (
                "submitted",
                f"Verified signed A2A card ({self.signer.key_id}); allocated QUIC Class 1 (WFQ) stream.",
                None,
            ),
            (
                "working",
                f"Checking alternate fulfillment capacity for order #{order_id} ({reason}) at WH-WEST-01.",
                None,
            ),
            (
                "artifact-ready",
                "Reserved Pacific Air priority slot (24h ETA) and prepared transfer manifest.",
                {
                    "artifactId": f"manifest-{order_id}",
                    "alternateWarehouse": "WH-WEST-01",
                    "carrier": "Pacific Air Priority",
                    "etaHours": 24,
                },
            ),
            (
                "completed",
                f"Escalation plan finalized for order #{order_id}; handed back to primary orchestrator.",
                None,
            ),
        ]

        for state, message, artifact in stages:
            transport_ms = 0.0
            if self.transport is not None:
                _, xfer = await self.transport.send_stream(
                    StreamClass.A2A_PEER,
                    f"a2a:{state}",
                    payload_bytes=1024,
                    is_speculative=False,
                )
                transport_ms = round(xfer.total_transport_ms, 2)
            elif step_delay_sec > 0:
                await asyncio.sleep(step_delay_sec)

            event: dict[str, Any] = {
                "taskId": task_id,
                "state": state,
                "streamClass": StreamClass.A2A_PEER.value,
                "orderId": order_id,
                "message": message,
                "transportMs": transport_ms,
            }
            if artifact is not None:
                event["artifact"] = artifact
            yield event

    async def stream_sse(
        self,
        *,
        order_id: str = "9012",
        reason: str = "delayed_at_hub",
        step_delay_sec: float = 0.06,
    ) -> AsyncIterator[str]:
        """Format A2A task lifecycle events as Server-Sent Events (`text/event-stream`)."""
        async for ev in self.stream_task_events(
            order_id=order_id, reason=reason, step_delay_sec=step_delay_sec
        ):
            yield f"event: {ev['state']}\ndata: {json.dumps(ev)}\n\n"
