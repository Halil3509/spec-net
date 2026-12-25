"""Layer-7 Speculative Tool Predictor, Confidence Scorer, and Divergence Detector.

Combines:
1. Transition N-gram workflow probabilities (e.g., lookup_order -> query_inventory_db: 0.84)
2. Partial Token Prefix Matcher that smoothly boosts confidence as streaming tokens align
3. Divergence Detector emitting CancelSpeculationEvent for instant 0-RTT RESET_STREAM preemption
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SpeculativePrediction:
    """Candidate speculative MCP tool call with calibrated confidence."""

    tool_name: str
    arguments: dict[str, Any]
    confidence: float
    source: str  # "ngram" | "prefix" | "combined"


@dataclass(slots=True)
class CancelSpeculationEvent:
    """Emitted when live LLM tokens or authoritative tool calls diverge from an in-flight speculation."""

    speculated_tool: str
    actual_tool: str
    reason: str
    stream_id: str | None = None


# Domain workflow transition priors P(next_tool | prev_tool)
DEFAULT_TRANSITIONS: dict[str, list[tuple[str, float]]] = {
    "__start__": [
        ("lookup_order", 0.86),
    ],
    "lookup_order": [
        ("query_inventory_db", 0.84),
        ("check_shipping_eta", 0.72),
        ("get_customer_tier", 0.52),
    ],
    "query_inventory_db": [
        ("check_shipping_eta", 0.81),
        ("reroute_shipment", 0.45),
    ],
    "check_shipping_eta": [
        ("get_customer_tier", 0.48),
    ],
}

# Keyword / partial-prefix cues that raise confidence while tokens stream
TOOL_TOKEN_CUES: dict[str, tuple[str, ...]] = {
    "lookup_order": ("order", "lookup", "lookup_order", "status"),
    "query_inventory_db": ("inventory", "stock", "warehouse", "query_inventory_db", "sku"),
    "check_shipping_eta": ("shipping", "eta", "transit", "carrier", "check_shipping_eta", "delivery"),
    "get_customer_tier": ("tier", "sla", "customer", "get_customer_tier", "enterprise"),
    "issue_refund": ("refund", "issue_refund", "reimburse", "credit"),
    "reroute_shipment": ("reroute", "reroute_shipment", "redirect"),
}


class SpeculativeToolPredictor:
    """Stateful per-turn Layer-7 speculative predictor and divergence detector."""

    def __init__(
        self,
        transitions: dict[str, list[tuple[str, float]]] | None = None,
    ) -> None:
        self.transitions = transitions or DEFAULT_TRANSITIONS
        self._last_tool: str = "__start__"
        self._token_buffer: str = ""
        self._active_speculation: SpeculativePrediction | None = None
        self._active_stream_id: str | None = None
        self._context_args: dict[str, Any] = {
            "order_id": "4821",
            "sku": "GPU-NV-RTX5090",
            "warehouse_id": "WH-EAST-02",
            "destination": "Boston, MA",
            "customer_id": "cust-882",
        }

    def reset(self, context_args: dict[str, Any] | None = None) -> None:
        self._last_tool = "__start__"
        self._token_buffer = ""
        self._active_speculation = None
        self._active_stream_id = None
        if context_args:
            self._context_args.update(context_args)

    def update_context(self, tool_result: dict[str, Any]) -> None:
        """Enrich predictor argument priors from completed tool responses."""
        for key in ("order_id", "sku", "warehouse_id", "destination", "customer_id"):
            if key in tool_result:
                self._context_args[key] = tool_result[key]

    @property
    def active_speculation(self) -> SpeculativePrediction | None:
        return self._active_speculation

    def set_active_speculation(self, pred: SpeculativePrediction, stream_id: str | None = None) -> None:
        self._active_speculation = pred
        self._active_stream_id = stream_id

    def clear_active_speculation(self) -> None:
        self._active_speculation = None
        self._active_stream_id = None

    def _build_args(self, tool_name: str) -> dict[str, Any]:
        if tool_name == "lookup_order":
            return {"order_id": self._context_args.get("order_id", "4821")}
        if tool_name == "query_inventory_db":
            return {
                "sku": self._context_args.get("sku", "GPU-NV-RTX5090"),
                "warehouse_id": self._context_args.get("warehouse_id", "WH-EAST-02"),
            }
        if tool_name == "check_shipping_eta":
            return {
                "warehouse_id": self._context_args.get("warehouse_id", "WH-EAST-02"),
                "destination": self._context_args.get("destination", "Boston, MA"),
            }
        if tool_name == "get_customer_tier":
            return {"customer_id": self._context_args.get("customer_id", "cust-882")}
        if tool_name == "issue_refund":
            return {"order_id": self._context_args.get("order_id", "4821"), "amount": 1999.0}
        return {"order_id": self._context_args.get("order_id", "9012"), "new_warehouse": "WH-WEST-01"}

    def predict_after_tool(self, completed_tool: str) -> list[SpeculativePrediction]:
        """Return ranked N-gram speculative predictions immediately after a tool completes."""
        self._last_tool = completed_tool
        self._token_buffer = ""
        candidates = self.transitions.get(completed_tool, [])
        return [
            SpeculativePrediction(
                tool_name=tname,
                arguments=self._build_args(tname),
                confidence=prob,
                source="ngram",
            )
            for tname, prob in candidates
        ]

    def observe_token(self, token: str) -> tuple[SpeculativePrediction | None, CancelSpeculationEvent | None]:
        """Feed a live streaming token; return updated top prediction and any divergence abort event."""
        self._token_buffer += token.lower()

        # Score all tools combining N-gram prior + partial token prefix match
        ngram_priors = dict(self.transitions.get(self._last_tool, []))
        best_tool: str | None = None
        best_conf = 0.0
        best_source = "prefix"

        for tool_name, cues in TOOL_TOKEN_CUES.items():
            prior = ngram_priors.get(tool_name, 0.15)
            matches = sum(1 for cue in cues if cue in self._token_buffer)
            if matches == 0 and tool_name not in ngram_priors:
                continue

            exact_name_hit = tool_name in self._token_buffer
            if exact_name_hit:
                conf = min(0.96, max(prior, 0.88) + 0.06)
                source = "combined"
            elif matches > 0:
                boost = min(0.28, 0.12 * matches)
                conf = min(0.93, prior + boost)
                source = "combined" if tool_name in ngram_priors else "prefix"
            else:
                conf = prior
                source = "ngram"

            if conf > best_conf:
                best_conf = conf
                best_tool = tool_name
                best_source = source

        # Divergence check against currently in-flight speculative stream
        cancel_event: CancelSpeculationEvent | None = None
        if (
            self._active_speculation is not None
            and best_tool is not None
            and best_tool != self._active_speculation.tool_name
            and best_conf >= 0.72
        ):
            cancel_event = CancelSpeculationEvent(
                speculated_tool=self._active_speculation.tool_name,
                actual_tool=best_tool,
                reason=f"Streaming token prefix pivoted toward '{best_tool}' (c={best_conf:.2f})",
                stream_id=self._active_stream_id,
            )
            self.clear_active_speculation()

        if best_tool is None:
            return None, cancel_event

        return (
            SpeculativePrediction(
                tool_name=best_tool,
                arguments=self._build_args(best_tool),
                confidence=round(best_conf, 4),
                source=best_source,
            ),
            cancel_event,
        )

    def check_authoritative_commit(self, actual_tool: str) -> tuple[bool, CancelSpeculationEvent | None]:
        """Compare committed authoritative tool call against active speculation.

        Returns:
            (speculative_hit, cancel_event_if_miss)
        """
        if self._active_speculation is None:
            self._last_tool = actual_tool
            self._token_buffer = ""
            return False, None

        spec_tool = self._active_speculation.tool_name
        stream_id = self._active_stream_id
        self.clear_active_speculation()
        self._last_tool = actual_tool
        self._token_buffer = ""

        if spec_tool == actual_tool:
            return True, None

        return (
            False,
            CancelSpeculationEvent(
                speculated_tool=spec_tool,
                actual_tool=actual_tool,
                reason=f"Authoritative LLM committed to '{actual_tool}' instead of speculated '{spec_tool}'",
                stream_id=stream_id,
            ),
        )
