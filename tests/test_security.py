"""Unit tests for SPEC-NET security gates: Read-Only Gate, Token Bucket, A2A Card Signer."""

from __future__ import annotations

import pytest

from specnet.core.security import (
    AgentCardSigner,
    ReadOnlySafetyGate,
    SpeculativeMutationBlockedError,
    TokenBucketPolicer,
)
from specnet.core.types import MCPPriority, MCPToolMetadata


def test_read_only_safety_gate_blocks_mutating_speculation() -> None:
    gate = ReadOnlySafetyGate()
    readonly_tool = MCPToolMetadata(
        name="query_inventory_db",
        description="Read inventory",
        read_only=True,
        idempotent=True,
    )
    mutating_tool = MCPToolMetadata(
        name="issue_refund",
        description="Issue customer refund",
        read_only=False,
        idempotent=False,
    )

    assert gate.validate(readonly_tool, MCPPriority.SPECULATIVE) is True
    assert gate.validate(mutating_tool, MCPPriority.AUTHORITATIVE) is True

    with pytest.raises(SpeculativeMutationBlockedError):
        gate.validate(mutating_tool, MCPPriority.SPECULATIVE, tenant_id="tenant-a")

    assert len(gate.audit_log) == 1
    assert gate.audit_log[0].action == "SPECULATIVE_MUTATION_BLOCKED"
    assert gate.audit_log[0].tool_name == "issue_refund"


def test_token_bucket_policer_enforces_rate_and_refills() -> None:
    policer = TokenBucketPolicer(rate_per_sec=2.0, capacity=3.0)
    t0 = 100.0
    assert policer.allow("t1", now=t0) is True
    assert policer.allow("t1", now=t0) is True
    assert policer.allow("t1", now=t0) is True
    # 4th immediate burst request exceeds capacity=3
    assert policer.allow("t1", now=t0) is False
    assert len(policer.audit_log) == 1

    # Different tenant is isolated
    assert policer.allow("t2", now=t0) is True

    # After 1.0s at 2/s, t1 has 2 tokens refilled
    assert policer.allow("t1", now=t0 + 1.0) is True
    assert policer.allow("t1", now=t0 + 1.0) is True
    assert policer.allow("t1", now=t0 + 1.0) is False


def test_a2a_agent_card_signing_and_tamper_detection() -> None:
    signer = AgentCardSigner()
    card = {
        "name": "LogisticsCoordinatorAgent",
        "version": "1.0.0",
        "url": "http://localhost:8000/a2a/tasks",
        "capabilities": {"streaming": True},
    }
    signed = signer.sign_card(card)
    assert signer.verify_card(signed) is True

    tampered = dict(signed)
    tampered["name"] = "MaliciousAgent"
    assert signer.verify_card(tampered) is False

    unsigned = dict(card)
    assert signer.verify_card(unsigned) is False
