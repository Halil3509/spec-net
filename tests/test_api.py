"""FastAPI REST & WebSocket integration tests for SPEC-NET."""

from __future__ import annotations

from fastapi.testclient import TestClient

from specnet.server.app import create_app


def test_health_and_ui_served() -> None:
    client = TestClient(create_app())
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["tools_registered"] >= 6

    ui = client.get("/")
    assert ui.status_code == 200
    assert "SPEC-NET" in ui.text


def test_well_known_agent_card_and_a2a_sse() -> None:
    client = TestClient(create_app())
    card_resp = client.get("/.well-known/agent-card.json")
    assert card_resp.status_code == 200
    card = card_resp.json()
    assert card["name"] == "LogisticsCoordinatorAgent"
    assert "signature" in card

    sse_resp = client.post("/a2a/tasks", json={"order_id": "9012", "reason": "delayed_at_hub"})
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["content-type"]
    assert "event: submitted" in sse_resp.text
    assert "event: completed" in sse_resp.text


def test_mcp_endpoint_enforces_safety_gate_and_ascc() -> None:
    client = TestClient(create_app())

    # 1. Read-only speculative call with high confidence -> 200 OK
    ok = client.post(
        "/mcp",
        headers={
            "Mcp-Method": "tools/call",
            "Mcp-Name": "lookup_order",
            "Mcp-Priority": "speculative",
            "Mcp-Confidence": "0.88",
            "Mcp-Idempotency-Key": "req-ok-1",
        },
        json={"jsonrpc": "2.0", "id": "1", "method": "tools/call", "params": {"arguments": {"order_id": "4821"}}},
    )
    assert ok.status_code == 200
    assert ok.json()["result"]["order_id"] == "4821"

    # 2. Mutating speculative call -> 403 SpeculativeMutationBlocked
    blocked = client.post(
        "/mcp",
        headers={
            "Mcp-Method": "tools/call",
            "Mcp-Name": "issue_refund",
            "Mcp-Priority": "speculative",
            "Mcp-Confidence": "0.95",
            "Mcp-Idempotency-Key": "req-bad-1",
        },
        json={"jsonrpc": "2.0", "id": "2", "method": "tools/call", "params": {"arguments": {"order_id": "4821"}}},
    )
    assert blocked.status_code == 403
    assert blocked.json()["error"]["type"] == "SpeculativeMutationBlocked"

    # 3. Low-confidence read-only speculative call -> 202 THROTTLED_BY_ASCC
    throttled = client.post(
        "/mcp",
        headers={
            "Mcp-Method": "tools/call",
            "Mcp-Name": "query_inventory_db",
            "Mcp-Priority": "speculative",
            "Mcp-Confidence": "0.20",
            "Mcp-Idempotency-Key": "req-low-1",
        },
        json={"jsonrpc": "2.0", "id": "3", "method": "tools/call", "params": {"arguments": {}}},
    )
    assert throttled.status_code == 202
    assert throttled.json()["meta"]["status"] == "THROTTLED_BY_ASCC"


def test_agent_run_and_benchmark_and_websocket() -> None:
    client = TestClient(create_app())

    # WebSocket telemetry initial snapshot + ping
    with client.websocket_connect("/ws/telemetry") as ws:
        initial = ws.receive_json()
        assert initial["type"] == "telemetry"
        assert initial["data"]["architecture"] == "spec_net"
        ws.send_text("ping")
        pong = ws.receive_json()
        assert pong["type"] == "telemetry"

    # Interactive agent run (safety gate scenario)
    agent_resp = client.post(
        "/api/agent/run",
        json={"prompt": "Issue refund for order #4821 — tests safety gate!"},
    )
    assert agent_resp.status_code == 200
    body = agent_resp.json()
    assert body["safety_blocked"] >= 1
    assert len(body["events"]) >= 2

    # Benchmark endpoint
    bench = client.post(
        "/api/benchmark/run",
        json={"seed": 20261214, "trials": 400, "rho": 0.72, "loss_rate": 0.008, "base_rtt_ms": 22.0},
    )
    assert bench.status_code == 200
    bdata = bench.json()
    assert set(bdata["summaries"].keys()) == {
        "stateful_mcp",
        "stateless_mcp",
        "naive_speculation",
        "spec_net",
    }
