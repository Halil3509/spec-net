"""Unit tests for SpeculativeToolPredictor, StreamingLLMClient, MCP Registry, and A2A Peer Agent."""

from __future__ import annotations

import pytest

from specnet.a2a.peer_agent import LogisticsCoordinatorAgent
from specnet.core.security import SpeculativeMutationBlockedError
from specnet.core.types import LLMBackendMode, MCPHeaders, MCPPriority
from specnet.mcp.demo_tools import create_demo_registry
from specnet.predictor.llm_backend import LLMBackendConfig, StreamingLLMClient
from specnet.predictor.pattern_predictor import SpeculativeToolPredictor


def test_predictor_ngram_and_hit_flow() -> None:
    predictor = SpeculativeToolPredictor()
    preds = predictor.predict_after_tool("lookup_order")
    assert len(preds) >= 2
    assert preds[0].tool_name == "query_inventory_db"
    assert preds[0].confidence == pytest.approx(0.84)

    predictor.set_active_speculation(preds[0], stream_id="str-001")
    hit, cancel = predictor.check_authoritative_commit("query_inventory_db")
    assert hit is True
    assert cancel is None


def test_predictor_divergence_triggers_cancel_event() -> None:
    predictor = SpeculativeToolPredictor()
    preds = predictor.predict_after_tool("lookup_order")
    predictor.set_active_speculation(preds[0], stream_id="str-002")

    # Stream tokens pivoting toward get_customer_tier
    cancel = None
    for tok in ["This ", "is ", "an ", "Enterprise ", "SLA ", "customer ", "tier ", "get_customer_tier "]:
        _, ev = predictor.observe_token(tok)
        if ev is not None:
            cancel = ev
            break

    assert cancel is not None
    assert cancel.speculated_tool == "query_inventory_db"
    assert cancel.actual_tool == "get_customer_tier"
    assert cancel.stream_id == "str-002"


def test_predictor_authoritative_miss_triggers_cancel() -> None:
    predictor = SpeculativeToolPredictor()
    preds = predictor.predict_after_tool("lookup_order")
    predictor.set_active_speculation(preds[0], stream_id="str-003")

    hit, cancel = predictor.check_authoritative_commit("check_shipping_eta")
    assert hit is False
    assert cancel is not None
    assert cancel.speculated_tool == "query_inventory_db"
    assert cancel.actual_tool == "check_shipping_eta"


@pytest.mark.asyncio
async def test_mcp_registry_readonly_vs_mutating_and_idempotency() -> None:
    registry = create_demo_registry()
    ok_headers = MCPHeaders(
        mcp_name="lookup_order",
        mcp_priority=MCPPriority.SPECULATIVE,
        mcp_confidence=0.86,
        mcp_idempotency_key="req-read-1",
    )
    resp = await registry.invoke(
        request_id="1",
        tool_name="lookup_order",
        arguments={"order_id": "4821"},
        headers=ok_headers,
        simulate_delay=False,
    )
    assert resp.result is not None
    assert resp.result["order_id"] == "4821"

    bad_headers = MCPHeaders(
        mcp_name="issue_refund",
        mcp_priority=MCPPriority.SPECULATIVE,
        mcp_confidence=0.92,
        mcp_idempotency_key="req-mut-1",
    )
    with pytest.raises(SpeculativeMutationBlockedError):
        await registry.invoke(
            request_id="2",
            tool_name="issue_refund",
            arguments={"order_id": "4821", "amount": 1999.0},
            headers=bad_headers,
            simulate_delay=False,
        )


@pytest.mark.asyncio
async def test_mock_llm_and_a2a_peer_agent_streams() -> None:
    llm = StreamingLLMClient(LLMBackendConfig(mode=LLMBackendMode.MOCK, token_delay_sec=0.0))
    tools_called: list[str] = []
    async for chunk in llm.stream_turn("Check order #4821 inventory and ETA"):
        if chunk.tool_call is not None:
            tools_called.append(chunk.tool_call.tool_name)
    assert tools_called == ["lookup_order", "query_inventory_db", "check_shipping_eta"]

    peer = LogisticsCoordinatorAgent()
    assert peer.verify_card() is True
    states = [ev["state"] async for ev in peer.stream_task_events(order_id="9012", step_delay_sec=0.0)]
    assert states == ["submitted", "working", "artifact-ready", "completed"]
