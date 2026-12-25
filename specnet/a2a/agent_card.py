"""A2A v1.0 Signed Agent Card generator and verifier."""

from __future__ import annotations

from typing import Any

from specnet.core.security import AgentCardSigner


def build_signed_agent_card(
    signer: AgentCardSigner,
    *,
    base_url: str = "http://localhost:8000",
) -> dict[str, Any]:
    """Construct and cryptographically sign the LogisticsCoordinatorAgent A2A v1.0 card."""
    card: dict[str, Any] = {
        "protocolVersion": "1.0",
        "name": "LogisticsCoordinatorAgent",
        "description": (
            "Horizontal A2A peer agent coordinating delayed-shipment escalation, "
            "carrier re-booking, and warehouse transfers over QUIC Class 1 (WFQ) streams."
        ),
        "url": f"{base_url.rstrip('/')}/a2a/tasks",
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "transportProfile": {
            "quicStreamClass": 1,
            "schedulingPolicy": "WFQ",
            "requiresSignedCard": True,
        },
        "skills": [
            {
                "id": "escalate-delayed-order",
                "name": "Escalate Delayed Order",
                "description": "Coordinate alternate warehouse allocation and expedited carrier pickup.",
            }
        ],
    }
    return signer.sign_card(card)
