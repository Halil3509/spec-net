"""Security gates for SPEC-NET: Read-Only Idempotency Gate, Token-Bucket Policer, A2A Card Signer."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any

from specnet.core.types import MCPPriority, MCPToolMetadata, SecurityAuditEvent


class SpeculativeMutationBlockedError(PermissionError):
    """Raised when a speculative request targets a non-read-only or non-idempotent MCP tool."""

    def __init__(self, tool_name: str, reason: str) -> None:
        self.tool_name = tool_name
        self.reason = reason
        super().__init__(f"SpeculativeMutationBlocked: tool '{tool_name}' — {reason}")


class ReadOnlySafetyGate:
    """Enforces that only read-only, idempotent MCP tools may execute speculatively."""

    def __init__(self) -> None:
        self.audit_log: list[SecurityAuditEvent] = []

    def validate(
        self,
        tool_meta: MCPToolMetadata,
        priority: MCPPriority,
        tenant_id: str = "default",
    ) -> bool:
        """Validate a request against the safety gate. Raises SpeculativeMutationBlockedError on violation."""
        if priority != MCPPriority.SPECULATIVE:
            return True

        if not tool_meta.read_only or not tool_meta.idempotent:
            reason = (
                f"Tool '{tool_meta.name}' is mutating or non-idempotent "
                f"(read_only={tool_meta.read_only}, idempotent={tool_meta.idempotent}); "
                "speculative execution is strictly prohibited."
            )
            self.audit_log.append(
                SecurityAuditEvent(
                    action="SPECULATIVE_MUTATION_BLOCKED",
                    tool_name=tool_meta.name,
                    tenant_id=tenant_id,
                    reason=reason,
                    blocked=True,
                )
            )
            raise SpeculativeMutationBlockedError(tool_meta.name, reason)

        return True


@dataclass(slots=True)
class _BucketState:
    tokens: float
    last_refill: float


class TokenBucketPolicer:
    """Per-tenant token-bucket policer for Class 0 authoritative streams (anti-priority-spoofing)."""

    def __init__(self, rate_per_sec: float = 20.0, capacity: float = 40.0) -> None:
        self.rate_per_sec = max(0.1, rate_per_sec)
        self.capacity = max(1.0, capacity)
        self._buckets: dict[str, _BucketState] = {}
        self.audit_log: list[SecurityAuditEvent] = []

    def allow(
        self,
        tenant_id: str = "default",
        cost: float = 1.0,
        now: float | None = None,
    ) -> bool:
        """Check if tenant has sufficient tokens to emit a Class 0 authoritative request."""
        ts = time.monotonic() if now is None else now
        bucket = self._buckets.get(tenant_id)
        if bucket is None:
            bucket = _BucketState(tokens=self.capacity, last_refill=ts)
            self._buckets[tenant_id] = bucket
        else:
            elapsed = max(0.0, ts - bucket.last_refill)
            bucket.tokens = min(self.capacity, bucket.tokens + elapsed * self.rate_per_sec)
            bucket.last_refill = ts

        if bucket.tokens >= cost:
            bucket.tokens -= cost
            return True

        self.audit_log.append(
            SecurityAuditEvent(
                action="CLASS0_TOKEN_BUCKET_EXCEEDED",
                tool_name="class_0_stream",
                tenant_id=tenant_id,
                reason=f"Tenant '{tenant_id}' exceeded Class 0 rate limit ({self.rate_per_sec}/s).",
                blocked=True,
            )
        )
        return False

    def remaining(self, tenant_id: str = "default") -> float:
        bucket = self._buckets.get(tenant_id)
        return self.capacity if bucket is None else bucket.tokens


class AgentCardSigner:
    """Cryptographic signer and verifier for A2A v1.0 Agent Cards (HMAC-SHA256)."""

    def __init__(self, secret_key: bytes | None = None, key_id: str = "specnet-a2a-key-1") -> None:
        self._secret_key = secret_key or secrets.token_bytes(32)
        self.key_id = key_id
        self.algorithm = "HMAC-SHA256"

    @staticmethod
    def _canonical_payload(card: dict[str, Any]) -> bytes:
        unsigned = {k: v for k, v in card.items() if k != "signature"}
        return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def sign_card(self, card: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of the Agent Card with a detached cryptographic signature block."""
        payload = self._canonical_payload(card)
        digest = hmac.new(self._secret_key, payload, hashlib.sha256).hexdigest()
        signed = dict(card)
        signed["signature"] = {
            "algorithm": self.algorithm,
            "key_id": self.key_id,
            "value": digest,
        }
        return signed

    def verify_card(self, card: dict[str, Any]) -> bool:
        """Verify an A2A Agent Card's signature before allocating a Class 1 QUIC stream."""
        sig = card.get("signature")
        if not isinstance(sig, dict):
            return False
        if sig.get("algorithm") != self.algorithm or sig.get("key_id") != self.key_id:
            return False
        provided = sig.get("value")
        if not isinstance(provided, str):
            return False

        expected = hmac.new(
            self._secret_key,
            self._canonical_payload(card),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(provided, expected)
