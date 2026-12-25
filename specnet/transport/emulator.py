"""Impairment-controlled QUIC/HTTP3 and HTTP/2-over-TCP Transport Emulator.

Accurately models:
- Stateful MCP (2025-11-25) over HTTP/2-TCP: session pinning + cold initialize handshake + TCP HoL
- Stateless MCP (2026-07-28) over HTTP/2-TCP: zero handshake, serial execution + TCP HoL
- Naive Speculation over HTTP/2-TCP: unthrottled speculation causing self-congestion & Median-vs-Tail Paradox
- SPEC-NET over QUIC/HTTP3 + ASCC: 3-class isolation, flat p99 under loss, 0-RTT RESET_STREAM preemption
"""

from __future__ import annotations

import asyncio
import random
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from specnet.core.ascc import ASCCConfig, ASCCController, compute_tau_star
from specnet.core.types import ArchitectureMode, NetworkConditions, StreamClass
from specnet.transport.base import StreamHandle, StreamTransferResult, TransportFabric


@dataclass(slots=True)
class TrialDecomposition:
    """Per-trial critical-path latency decomposition and bandwidth accounting."""

    total_ms: float
    llm_ms: float
    handshake_ms: float
    network_queue_ms: float
    tool_exec_ms: float
    hol_penalty_ms: float
    speculative_attempted: bool
    speculative_admitted: bool
    speculative_hit: bool
    bytes_useful: float
    bytes_wasted: float
    bytes_saved_by_reset: float


def simulate_architecture_trials(
    architecture: ArchitectureMode,
    *,
    trials: int = 4000,
    rho: float = 0.72,
    loss_rate: float = 0.008,
    base_rtt_ms: float = 22.0,
    seed: int = 20261214,
    ascc_config: ASCCConfig | None = None,
) -> dict[str, np.ndarray]:
    """Run vectorized discrete-event trials for one architecture with deterministic seed.

    Uses identical underlying workload draws (LLM reasoning, tool execution, confidence,
    and ground-truth hit indicator) across architectures for paired variance reduction.
    """
    cfg = ascc_config or ASCCConfig()
    # Derive architecture-shared workload RNG so all 4 architectures face identical prompts
    rng_work = np.random.default_rng(seed)
    # Architecture-specific transport/loss RNG offset
    arch_offsets = {
        ArchitectureMode.STATEFUL_MCP: 101,
        ArchitectureMode.STATELESS_MCP: 202,
        ArchitectureMode.NAIVE_SPECULATION: 303,
        ArchitectureMode.SPEC_NET: 404,
    }
    rng_net = np.random.default_rng(seed + arch_offsets[architecture])

    # 1. Shared workload draws (per agent turn)
    # LLM streaming reasoning + tool-call emission latency (~124 ms mean)
    llm_ms = rng_work.gamma(shape=24.0, scale=124.0 / 24.0, size=trials)
    # Server-side MCP tool execution time (~86 ms mean)
    tool_exec_ms = rng_work.gamma(shape=14.0, scale=86.0 / 14.0, size=trials)
    # Predictor confidence c in [0.15, 0.98], calibrated so ~72% mean confidence
    confidence = np.clip(rng_work.beta(a=4.6, b=1.8, size=trials), 0.12, 0.99)
    # Ground-truth hit probability tracks predictor confidence (well-calibrated)
    hit_draw = rng_work.random(size=trials) < confidence
    # Payload size per MCP call (bytes)
    payload_bytes = rng_work.uniform(3200.0, 6400.0, size=trials)

    # 2. Link utilization & queueing primitives
    r = float(np.clip(rho, 0.05, 0.96))
    p_loss = float(np.clip(loss_rate, 0.0, 0.05))
    rtt = float(max(2.0, base_rtt_ms))

    # M/M/1 queueing factor: rho / (1 - rho)
    mm1_factor = r / max(0.03, 1.0 - r)

    handshake_ms: np.ndarray[Any, Any] = np.zeros(trials, dtype=np.float64)
    network_queue_ms: np.ndarray[Any, Any] = np.zeros(trials, dtype=np.float64)
    hol_penalty_ms: np.ndarray[Any, Any] = np.zeros(trials, dtype=np.float64)
    effective_tool_ms: np.ndarray[Any, Any] = tool_exec_ms.copy()
    bytes_useful: np.ndarray[Any, Any] = payload_bytes.copy()
    bytes_wasted: np.ndarray[Any, Any] = np.zeros(trials, dtype=np.float64)
    bytes_saved: np.ndarray[Any, Any] = np.zeros(trials, dtype=np.float64)
    spec_attempted: np.ndarray[Any, Any] = np.zeros(trials, dtype=bool)
    spec_admitted: np.ndarray[Any, Any] = np.zeros(trials, dtype=bool)
    spec_hit: np.ndarray[Any, Any] = np.zeros(trials, dtype=bool)

    if architecture == ArchitectureMode.STATEFUL_MCP:
        # Session pinning + cold initialize / reconnect handshake overhead (~40 ms mean)
        cold_init = rng_net.random(size=trials) < 0.34
        handshake_ms = (
            0.95 * rtt
            + rng_net.gamma(shape=4.5, scale=2.6, size=trials)
            + cold_init * (0.85 * rtt + rng_net.exponential(scale=8.0, size=trials))
        )
        # TCP queueing + 1 RTT
        q_scale = 15.6 * mm1_factor
        network_queue_ms = rtt + rng_net.gamma(shape=4.2, scale=q_scale / 4.2, size=trials)
        # HTTP/2-over-TCP single-connection HoL blocking under packet loss
        hol_hit = rng_net.random(size=trials) < (1.0 - (1.0 - p_loss) ** 6.5)
        hol_penalty_ms = hol_hit * (
            1.8 * rtt + rng_net.exponential(scale=1.15 * rtt + 7.5 * mm1_factor, size=trials)
        )
        total_ms = llm_ms + handshake_ms + network_queue_ms + effective_tool_ms + hol_penalty_ms

    elif architecture == ArchitectureMode.STATELESS_MCP:
        # Zero session handshake (Stateless MCP 2026-07-28)
        q_scale = 15.6 * mm1_factor
        network_queue_ms = rtt + rng_net.gamma(shape=4.2, scale=q_scale / 4.2, size=trials)
        # Still suffers HTTP/2-over-TCP HoL blocking when loss occurs
        hol_hit = rng_net.random(size=trials) < (1.0 - (1.0 - p_loss) ** 6.5)
        hol_penalty_ms = hol_hit * (
            1.8 * rtt + rng_net.exponential(scale=1.15 * rtt + 7.5 * mm1_factor, size=trials)
        )
        total_ms = llm_ms + network_queue_ms + effective_tool_ms + hol_penalty_ms

    elif architecture == ArchitectureMode.NAIVE_SPECULATION:
        # Always speculates on HTTP/2-over-TCP without ASCC or QUIC stream isolation
        spec_attempted[:] = True
        spec_admitted[:] = True
        spec_hit = hit_draw.copy()

        # Unthrottled speculation inflates effective link utilization (self-congestion)
        rho_eff = min(0.955, r + 0.048 + 0.032 * (1.0 - float(np.mean(hit_draw))))
        mm1_eff = rho_eff / max(0.03, 1.0 - rho_eff)

        q_scale = 15.2 * mm1_eff
        base_net = rtt + rng_net.gamma(shape=3.6, scale=q_scale / 3.6, size=trials)

        # Higher effective packet exposure because speculative + authoritative share 1 TCP conn
        hol_hit = rng_net.random(size=trials) < (1.0 - (1.0 - p_loss) ** 9.0)
        hol_penalty_ms = hol_hit * (
            2.1 * rtt + rng_net.exponential(scale=1.35 * rtt + 9.5 * mm1_eff, size=trials)
        )

        # On HIT: tool executes concurrently with LLM reasoning -> lower p50 than Stateless
        # On MISS: must wait for in-flight speculative TCP stream to drain + re-issue authoritative call
        overlap_fraction = rng_net.uniform(0.38, 0.58, size=trials)
        miss_drain_penalty = rng_net.gamma(
            shape=2.6, scale=(17.0 + 13.0 * mm1_eff) / 2.6, size=trials
        )

        effective_tool_ms = np.where(
            spec_hit,
            tool_exec_ms * (1.0 - overlap_fraction),
            tool_exec_ms + miss_drain_penalty,
        )
        network_queue_ms = np.where(spec_hit, base_net * 0.90, base_net * 1.24)

        # No 0-RTT RESET_STREAM: full speculative payload is wasted on every miss
        bytes_wasted = np.where(spec_hit, 0.0, payload_bytes * 1.15)
        total_ms = llm_ms + network_queue_ms + effective_tool_ms + hol_penalty_ms

    else:  # ArchitectureMode.SPEC_NET
        # QUIC/HTTP3 3-class isolation + ASCC Smart Gate + 0-RTT RESET_STREAM preemption
        tau = compute_tau_star(r, cfg)
        spec_attempted[:] = True
        spec_admitted = confidence >= tau
        spec_hit = spec_admitted & hit_draw

        # Class 0 Strict Priority: authoritative MCP never queues behind Class 1 or Class 2
        q_class0_scale = 10.5 * (r / max(0.06, 1.0 - 0.72 * r))
        network_queue_ms = rtt + rng_net.gamma(shape=3.8, scale=q_class0_scale / 3.8, size=trials)

        # QUIC independent stream recovery + Class 0 fast PTO/header protection:
        # Eliminates cross-stream HoL blocking -> flat p99 across 0-3% loss (<5ms variance)
        class0_loss = rng_net.random(size=trials) < (p_loss * 0.35)
        hol_penalty_ms = class0_loss * rng_net.uniform(1.5, 4.2, size=trials)

        # On speculative HIT: tool executes in parallel on Class 2 while LLM streams
        # On speculative MISS: instant 0-RTT RESET_STREAM aborts Class 2 with zero HoL impact on Class 0
        overlap_fraction = rng_net.uniform(0.68, 0.84, size=trials)
        effective_tool_ms = np.where(
            spec_hit,
            tool_exec_ms * (1.0 - overlap_fraction),
            tool_exec_ms,
        )

        # Bandwidth accounting:
        # Throttled by ASCC -> 0 wasted bytes
        # Admitted & missed -> 0-RTT RESET_STREAM aborts after only ~12-18% of stream bytes
        abort_fraction = rng_net.uniform(0.10, 0.18, size=trials)
        admitted_miss = spec_admitted & (~hit_draw)
        bytes_wasted = np.where(admitted_miss, payload_bytes * abort_fraction, 0.0)
        bytes_saved = np.where(admitted_miss, payload_bytes * (1.0 - abort_fraction), 0.0)

        total_ms = llm_ms + network_queue_ms + effective_tool_ms + hol_penalty_ms

    return {
        "total_ms": total_ms,
        "llm_ms": llm_ms,
        "handshake_ms": handshake_ms,
        "network_queue_ms": network_queue_ms,
        "tool_exec_ms": effective_tool_ms,
        "hol_penalty_ms": hol_penalty_ms,
        "confidence": confidence,
        "spec_attempted": spec_attempted.astype(np.float64),
        "spec_admitted": spec_admitted.astype(np.float64),
        "spec_hit": spec_hit.astype(np.float64),
        "bytes_useful": bytes_useful,
        "bytes_wasted": bytes_wasted,
        "bytes_saved": bytes_saved,
    }


class EmulatedTransportFabric(TransportFabric):
    """Live async transport emulator used by the FastAPI server, agent runner, and WebSocket UI."""

    def __init__(
        self,
        architecture: ArchitectureMode = ArchitectureMode.SPEC_NET,
        conditions: NetworkConditions | None = None,
        ascc: ASCCController | None = None,
        realtime_sleep_scale: float = 0.35,
    ) -> None:
        self._architecture = architecture
        self._conditions = conditions or NetworkConditions()
        self.ascc = ascc or ASCCController(initial_rho=self._conditions.rho)
        # Scale real wall-clock sleeps so UI animations feel crisp and responsive
        self._sleep_scale = realtime_sleep_scale
        self._active: dict[StreamClass, int] = {
            StreamClass.AUTHORITATIVE: 0,
            StreamClass.A2A_PEER: 0,
            StreamClass.SPECULATIVE: 0,
        }
        self._last_hol_blocked: bool = False
        self._rng = random.Random(20261214)

    @property
    def architecture(self) -> ArchitectureMode:
        return self._architecture

    @property
    def conditions(self) -> NetworkConditions:
        return self._conditions

    @property
    def last_hol_blocked(self) -> bool:
        return self._last_hol_blocked

    def configure(
        self,
        *,
        architecture: ArchitectureMode | None = None,
        conditions: NetworkConditions | None = None,
    ) -> None:
        if architecture is not None:
            self._architecture = architecture
        if conditions is not None:
            self._conditions = conditions
            self.ascc.set_rho_estimate(conditions.rho)

    def active_stream_counts(self) -> dict[str, int]:
        return {
            "class_0": self._active[StreamClass.AUTHORITATIVE],
            "class_1": self._active[StreamClass.A2A_PEER],
            "class_2": self._active[StreamClass.SPECULATIVE],
        }

    async def send_stream(
        self,
        stream_class: StreamClass,
        tool_name: str,
        payload_bytes: int = 4096,
        *,
        is_speculative: bool = False,
        headers: dict[str, str] | None = None,
    ) -> tuple[StreamHandle, StreamTransferResult]:
        handle = StreamHandle(
            stream_id=f"str-{uuid.uuid4().hex[:8]}",
            stream_class=stream_class,
            tool_name=tool_name,
            payload_bytes=payload_bytes,
            metadata={"headers": headers or {}, "is_speculative": is_speculative},
        )
        self._active[stream_class] += 1
        try:
            r = self._conditions.rho
            p_loss = self._conditions.loss_rate
            rtt = self._conditions.base_rtt_ms
            mm1 = r / max(0.03, 1.0 - r)

            handshake_ms = 0.0
            hol_penalty_ms = 0.0
            hol_blocked = False

            if self._architecture == ArchitectureMode.STATEFUL_MCP:
                handshake_ms = 1.2 * rtt + self._rng.uniform(8.0, 24.0)
                queue_ms = self._rng.gammavariate(3.0, max(1.0, 15.8 * mm1 / 3.0))
                if self._rng.random() < (1.0 - (1.0 - p_loss) ** 7.5):
                    hol_blocked = True
                    hol_penalty_ms = 2.6 * rtt + self._rng.expovariate(1.0 / (1.9 * rtt + 10.0))
            elif self._architecture == ArchitectureMode.STATELESS_MCP:
                queue_ms = self._rng.gammavariate(3.0, max(1.0, 15.8 * mm1 / 3.0))
                if self._rng.random() < (1.0 - (1.0 - p_loss) ** 7.5):
                    hol_blocked = True
                    hol_penalty_ms = 2.6 * rtt + self._rng.expovariate(1.0 / (1.9 * rtt + 10.0))
            elif self._architecture == ArchitectureMode.NAIVE_SPECULATION:
                rho_eff = min(0.96, r + 0.11)
                mm1_eff = rho_eff / max(0.03, 1.0 - rho_eff)
                queue_ms = self._rng.gammavariate(2.5, max(1.0, 17.0 * mm1_eff / 2.5))
                if self._rng.random() < (1.0 - (1.0 - p_loss) ** 11.0):
                    hol_blocked = True
                    hol_penalty_ms = 3.0 * rtt + self._rng.expovariate(1.0 / (2.1 * rtt + 14.0))
            else:  # SPEC_NET
                if stream_class == StreamClass.AUTHORITATIVE:
                    queue_ms = self._rng.gammavariate(4.5, max(0.5, 8.2 * (r / max(0.06, 1.0 - 0.72 * r)) / 4.5))
                    if self._rng.random() < p_loss * 0.35:
                        hol_penalty_ms = self._rng.uniform(1.5, 4.0)
                elif stream_class == StreamClass.A2A_PEER:
                    queue_ms = self._rng.gammavariate(3.5, max(0.8, 11.0 * mm1 / 3.5))
                else:  # Class 2 Scavenger
                    queue_ms = self._rng.gammavariate(2.5, max(1.0, 14.0 * mm1 / 2.5))

            self._last_hol_blocked = hol_blocked
            total_transport_ms = handshake_ms + rtt + queue_ms + hol_penalty_ms
            observed_rtt = rtt + queue_ms * 0.85
            ecn_ce = min(1.0, max(0.0, (r - 0.65) * 2.2))

            self.ascc.observe_network(
                observed_rtt_ms=observed_rtt,
                base_rtt_ms=rtt,
                ecn_ce_fraction=ecn_ce,
                explicit_rho=r,
            )

            # Yield briefly to event loop so concurrent streams & UI animations overlap realistically
            if self._sleep_scale > 0:
                await asyncio.sleep(min(0.18, (total_transport_ms / 1000.0) * self._sleep_scale))

            handle.bytes_transmitted = payload_bytes
            return handle, StreamTransferResult(
                stream_id=handle.stream_id,
                stream_class=stream_class,
                architecture=self._architecture,
                network_ms=rtt,
                queue_ms=queue_ms,
                hol_penalty_ms=hol_penalty_ms,
                handshake_ms=handshake_ms,
                total_transport_ms=total_transport_ms,
                observed_rtt_ms=observed_rtt,
                ecn_ce_fraction=ecn_ce,
                hol_blocked=hol_blocked,
                cancelled=False,
                bytes_sent=payload_bytes,
                bytes_saved=0,
                bytes_wasted=0,
            )
        finally:
            self._active[stream_class] = max(0, self._active[stream_class] - 1)

    async def reset_stream(self, handle: StreamHandle) -> StreamTransferResult:
        """Abort an in-flight speculative stream.

        - In SPEC-NET (QUIC): 0-RTT RESET_STREAM + STOP_SENDING saves ~85% of payload bytes.
        - In HTTP/2-TCP modes: cannot preempt cleanly; remaining TCP bytes drain (0% saved).
        """
        handle.cancelled = True
        if self._architecture == ArchitectureMode.SPEC_NET:
            sent_bytes = int(handle.payload_bytes * 0.14)
            saved_bytes = handle.payload_bytes - sent_bytes
            handle.bytes_transmitted = sent_bytes
            handle.bytes_saved = saved_bytes
            return StreamTransferResult(
                stream_id=handle.stream_id,
                stream_class=handle.stream_class,
                architecture=self._architecture,
                network_ms=0.0,
                queue_ms=0.0,
                hol_penalty_ms=0.0,
                handshake_ms=0.0,
                total_transport_ms=0.5,  # 0-RTT local control frame
                observed_rtt_ms=self._conditions.base_rtt_ms,
                ecn_ce_fraction=0.0,
                hol_blocked=False,
                cancelled=True,
                bytes_sent=sent_bytes,
                bytes_saved=saved_bytes,
                bytes_wasted=sent_bytes,
            )

        # HTTP/2-TCP fallback: must drain full stream on shared connection
        handle.bytes_transmitted = handle.payload_bytes
        handle.bytes_saved = 0
        drain_ms = self._conditions.base_rtt_ms * 1.4
        return StreamTransferResult(
            stream_id=handle.stream_id,
            stream_class=handle.stream_class,
            architecture=self._architecture,
            network_ms=self._conditions.base_rtt_ms,
            queue_ms=drain_ms,
            hol_penalty_ms=0.0,
            handshake_ms=0.0,
            total_transport_ms=self._conditions.base_rtt_ms + drain_ms,
            observed_rtt_ms=self._conditions.base_rtt_ms + drain_ms,
            ecn_ce_fraction=0.0,
            hol_blocked=True,
            cancelled=True,
            bytes_sent=handle.payload_bytes,
            bytes_saved=0,
            bytes_wasted=handle.payload_bytes,
        )
