"""Tests for SPEC-NET transport fabric, HoL isolation, RESET_STREAM savings, and paper invariants."""

from __future__ import annotations

import pytest

from specnet.core.types import ArchitectureMode, NetworkConditions, StreamClass
from specnet.sim.paper_benchmark import run_paper_benchmark
from specnet.transport.emulator import EmulatedTransportFabric


@pytest.mark.asyncio
async def test_reset_stream_saves_bytes_in_specnet_vs_tcp() -> None:
    specnet_fabric = EmulatedTransportFabric(
        architecture=ArchitectureMode.SPEC_NET,
        conditions=NetworkConditions(rho=0.72, loss_rate=0.008, base_rtt_ms=22.0),
        realtime_sleep_scale=0.0,
    )
    handle, _ = await specnet_fabric.send_stream(
        StreamClass.SPECULATIVE, "query_inventory_db", payload_bytes=4096, is_speculative=True
    )
    abort_res = await specnet_fabric.reset_stream(handle)
    assert abort_res.cancelled is True
    assert abort_res.bytes_saved > 3000
    assert abort_res.hol_blocked is False

    tcp_fabric = EmulatedTransportFabric(
        architecture=ArchitectureMode.NAIVE_SPECULATION,
        conditions=NetworkConditions(rho=0.72, loss_rate=0.008, base_rtt_ms=22.0),
        realtime_sleep_scale=0.0,
    )
    tcp_handle, _ = await tcp_fabric.send_stream(
        StreamClass.SPECULATIVE, "query_inventory_db", payload_bytes=4096, is_speculative=True
    )
    tcp_abort = await tcp_fabric.reset_stream(tcp_handle)
    assert tcp_abort.bytes_saved == 0
    assert tcp_abort.bytes_wasted == 4096


def test_paper_benchmark_reproduces_core_invariants() -> None:
    report = run_paper_benchmark(seed=20261214, trials=4000, rho=0.72, loss_rate=0.008)
    s_stateful = report.summaries[ArchitectureMode.STATEFUL_MCP.value]
    s_stateless = report.summaries[ArchitectureMode.STATELESS_MCP.value]
    s_naive = report.summaries[ArchitectureMode.NAIVE_SPECULATION.value]
    s_specnet = report.summaries[ArchitectureMode.SPEC_NET.value]

    # 1. Stateful > Stateless due to session handshake overhead
    assert s_stateful.mean_ms > s_stateless.mean_ms + 20.0
    assert s_stateful.p50_ms > s_stateless.p50_ms + 20.0

    # 2. Median-vs-Tail Paradox: Naive Speculation beats Stateless on p50, but collapses on p99
    assert s_naive.p50_ms < s_stateless.p50_ms
    assert s_naive.p99_ms > s_stateless.p99_ms * 1.15

    # 3. SPEC-NET dominates across mean, p50, and p99
    assert s_specnet.mean_ms < s_stateless.mean_ms - 55.0
    assert s_specnet.p50_ms < s_naive.p50_ms - 45.0
    assert s_specnet.p99_ms < s_stateless.p99_ms - 70.0

    # 4. Flat p99 across 0% - 3% WAN packet loss (< 5 ms variance) for SPEC-NET
    specnet_loss_p99 = report.loss_sweep["p99_ms"][ArchitectureMode.SPEC_NET.value]
    assert max(specnet_loss_p99) - min(specnet_loss_p99) < 5.0

    # 5. > 90% reduction in wasted bandwidth at rho = 0.90
    idx90 = report.utilization_sweep["rho"].index(0.90)
    naive_bw = report.utilization_sweep["naive_speculation_wasted_pct"][idx90]
    spec_bw = report.utilization_sweep["spec_net_wasted_pct"][idx90]
    assert naive_bw > 15.0
    assert spec_bw < naive_bw * 0.10
