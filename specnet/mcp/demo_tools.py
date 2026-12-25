"""Built-in e-commerce / operations sandbox MCP tools (read-only and mutating)."""

from __future__ import annotations

from typing import Any

from specnet.core.security import ReadOnlySafetyGate
from specnet.core.types import MCPToolMetadata
from specnet.mcp.registry import MCPToolRegistry

_ORDERS_DB: dict[str, dict[str, Any]] = {
    "4821": {
        "order_id": "4821",
        "customer_id": "cust-882",
        "status": "processing",
        "sku": "GPU-NV-RTX5090",
        "quantity": 1,
        "warehouse_id": "WH-EAST-02",
        "destination": "Boston, MA",
        "total_usd": 1999.00,
    },
    "9012": {
        "order_id": "9012",
        "customer_id": "cust-104",
        "status": "delayed_at_hub",
        "sku": "SRV-RACK-4U",
        "quantity": 2,
        "warehouse_id": "WH-CENTRAL-05",
        "destination": "Austin, TX",
        "total_usd": 4250.00,
    },
}

_INVENTORY_DB: dict[tuple[str, str], dict[str, Any]] = {
    ("GPU-NV-RTX5090", "WH-EAST-02"): {
        "sku": "GPU-NV-RTX5090",
        "warehouse_id": "WH-EAST-02",
        "in_stock": 14,
        "reserved": 3,
        "restock_eta_days": 4,
    },
    ("SRV-RACK-4U", "WH-CENTRAL-05"): {
        "sku": "SRV-RACK-4U",
        "warehouse_id": "WH-CENTRAL-05",
        "in_stock": 0,
        "reserved": 2,
        "restock_eta_days": 6,
        "alternate_warehouse": "WH-WEST-01",
    },
}

_SHIPPING_DB: dict[str, dict[str, Any]] = {
    "WH-EAST-02": {"carrier": "AeroFreight Express", "eta_hours": 18, "on_time_prob": 0.96},
    "WH-CENTRAL-05": {"carrier": "Midwest Ground", "eta_hours": 64, "on_time_prob": 0.71},
    "WH-WEST-01": {"carrier": "Pacific Air", "eta_hours": 24, "on_time_prob": 0.94},
}

_CUSTOMERS_DB: dict[str, dict[str, Any]] = {
    "cust-882": {"customer_id": "cust-882", "tier": "Enterprise Platinum", "sla_hours": 24},
    "cust-104": {"customer_id": "cust-104", "tier": "Enterprise Gold", "sla_hours": 48},
}


def _lookup_order(args: dict[str, Any]) -> dict[str, Any]:
    oid = str(args.get("order_id", "4821")).lstrip("#")
    return dict(_ORDERS_DB.get(oid, _ORDERS_DB["4821"]))


def _query_inventory_db(args: dict[str, Any]) -> dict[str, Any]:
    sku = str(args.get("sku", "GPU-NV-RTX5090"))
    wh = str(args.get("warehouse_id", "WH-EAST-02"))
    return dict(
        _INVENTORY_DB.get(
            (sku, wh),
            {"sku": sku, "warehouse_id": wh, "in_stock": 9, "reserved": 1, "restock_eta_days": 3},
        )
    )


def _check_shipping_eta(args: dict[str, Any]) -> dict[str, Any]:
    wh = str(args.get("warehouse_id", "WH-EAST-02"))
    dest = str(args.get("destination", "Boston, MA"))
    info = dict(_SHIPPING_DB.get(wh, _SHIPPING_DB["WH-EAST-02"]))
    info["warehouse_id"] = wh
    info["destination"] = dest
    return info


def _get_customer_tier(args: dict[str, Any]) -> dict[str, Any]:
    cid = str(args.get("customer_id", "cust-882"))
    return dict(_CUSTOMERS_DB.get(cid, _CUSTOMERS_DB["cust-882"]))


def _issue_refund(args: dict[str, Any]) -> dict[str, Any]:
    oid = str(args.get("order_id", "4821")).lstrip("#")
    amount = float(args.get("amount", _ORDERS_DB.get(oid, {}).get("total_usd", 100.0)))
    return {
        "refund_id": f"ref-{oid}-auth",
        "order_id": oid,
        "amount_usd": amount,
        "status": "refund_issued_authoritatively",
    }


def _reroute_shipment(args: dict[str, Any]) -> dict[str, Any]:
    oid = str(args.get("order_id", "9012")).lstrip("#")
    new_wh = str(args.get("new_warehouse", "WH-WEST-01"))
    return {
        "order_id": oid,
        "new_warehouse": new_wh,
        "status": "rerouted_authoritatively",
    }


def create_demo_registry(safety_gate: ReadOnlySafetyGate | None = None) -> MCPToolRegistry:
    """Create a Stateless MCP registry pre-populated with read-only and mutating demo tools."""
    registry = MCPToolRegistry(safety_gate=safety_gate)

    registry.register(
        MCPToolMetadata(
            name="lookup_order",
            description="Look up order status, SKU, warehouse ID, and destination.",
            read_only=True,
            idempotent=True,
            simulated_exec_ms=(45.0, 78.0),
            parameters_schema={"order_id": "string"},
        ),
        _lookup_order,
    )
    registry.register(
        MCPToolMetadata(
            name="query_inventory_db",
            description="Query warehouse inventory stock level and restock ETA for a SKU.",
            read_only=True,
            idempotent=True,
            simulated_exec_ms=(55.0, 95.0),
            parameters_schema={"sku": "string", "warehouse_id": "string"},
        ),
        _query_inventory_db,
    )
    registry.register(
        MCPToolMetadata(
            name="check_shipping_eta",
            description="Estimate carrier transit ETA from warehouse to destination.",
            read_only=True,
            idempotent=True,
            simulated_exec_ms=(48.0, 86.0),
            parameters_schema={"warehouse_id": "string", "destination": "string"},
        ),
        _check_shipping_eta,
    )
    registry.register(
        MCPToolMetadata(
            name="get_customer_tier",
            description="Fetch customer SLA priority tier.",
            read_only=True,
            idempotent=True,
            simulated_exec_ms=(32.0, 60.0),
            parameters_schema={"customer_id": "string"},
        ),
        _get_customer_tier,
    )
    # Mutating tools — strictly blocked from speculative execution by ReadOnlySafetyGate
    registry.register(
        MCPToolMetadata(
            name="issue_refund",
            description="Issue a monetary refund for an order (MUTATING: non-speculative).",
            read_only=False,
            idempotent=False,
            simulated_exec_ms=(65.0, 110.0),
            parameters_schema={"order_id": "string", "amount": "number"},
        ),
        _issue_refund,
    )
    registry.register(
        MCPToolMetadata(
            name="reroute_shipment",
            description="Reroute an active shipment to another warehouse (MUTATING: non-speculative).",
            read_only=False,
            idempotent=False,
            simulated_exec_ms=(60.0, 105.0),
            parameters_schema={"order_id": "string", "new_warehouse": "string"},
        ),
        _reroute_shipment,
    )
    return registry
