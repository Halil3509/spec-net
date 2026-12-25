"""Command-line interface for SPEC-NET: `specnet serve`, `specnet bench`, `specnet demo`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

import uvicorn

from specnet import __version__
from specnet.a2a.peer_agent import LogisticsCoordinatorAgent
from specnet.core.ascc import ASCCController
from specnet.core.types import ArchitectureMode, LLMBackendMode, NetworkConditions
from specnet.mcp.demo_tools import create_demo_registry
from specnet.predictor.llm_backend import LLMBackendConfig, StreamingLLMClient
from specnet.server.app import create_app
from specnet.server.orchestrator import SpecNetOrchestrator
from specnet.sim.paper_benchmark import ARCH_ORDER, export_benchmark_artifacts, run_paper_benchmark
from specnet.transport.emulator import EmulatedTransportFabric


def _cmd_serve(args: argparse.Namespace) -> int:
    app = create_app(transport_mode=args.transport)
    print(f"SPEC-NET v{__version__} listening on http://{args.host}:{args.port} (transport={args.transport})")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    report = run_paper_benchmark(
        seed=args.seed,
        trials=args.trials,
        rho=args.rho,
        loss_rate=args.loss,
        base_rtt_ms=args.rtt,
    )

    print(
        f"\nSPEC-NET Paper Benchmark (seed={report.seed}, trials={report.trials}, "
        f"rho={report.rho:.2f}, loss={report.loss_rate * 100:.2f}%, rtt={report.base_rtt_ms:.1f}ms, "
        f"tau*={report.tau_star:.3f})"
    )
    print("-" * 102)
    print(
        f"{'Architecture':<32} {'Mean(ms)':>9} {'p50(ms)':>9} {'p95(ms)':>9} "
        f"{'p99(ms)':>9} {'WasteBW%':>9} {'Admit%':>8} {'Hit%':>8}"
    )
    print("-" * 102)
    for arch in ARCH_ORDER:
        s = report.summaries[arch.value]
        print(
            f"{s.label:<32} {s.mean_ms:>9.2f} {s.p50_ms:>9.2f} {s.p95_ms:>9.2f} "
            f"{s.p99_ms:>9.2f} {s.wasted_bw_pct:>8.2f}% "
            f"{s.spec_admission_rate * 100:>7.1f}% {s.spec_hit_rate * 100:>7.1f}%"
        )
    print("-" * 102)

    if args.out:
        paths = export_benchmark_artifacts(report, Path(args.out))
        print(f"Artifacts written to {Path(args.out).resolve()}:")
        for key, path in paths.items():
            print(f"  - {key}: {path.name}")
    return 0


async def _run_demo_async(args: argparse.Namespace) -> int:
    arch = ArchitectureMode(args.arch)
    cond = NetworkConditions(rho=args.rho, loss_rate=args.loss, base_rtt_ms=args.rtt)
    ascc = ASCCController(initial_rho=cond.rho)
    transport = EmulatedTransportFabric(
        architecture=arch,
        conditions=cond,
        ascc=ascc,
        realtime_sleep_scale=0.1,
    )
    registry = create_demo_registry()
    a2a_agent = LogisticsCoordinatorAgent(transport=transport)
    llm_cfg = LLMBackendConfig(
        mode=LLMBackendMode(args.llm_mode),
        base_url=args.llm_base_url,
        model=args.llm_model,
        token_delay_sec=0.008,
    )
    orchestrator = SpecNetOrchestrator(
        transport=transport,
        registry=registry,
        a2a_agent=a2a_agent,
        llm_client=StreamingLLMClient(llm_cfg),
        ascc=ascc,
    )

    print(f"\n[SPEC-NET Demo] arch={arch.value} rho={cond.rho:.2f} loss={cond.loss_rate*100:.1f}% llm={llm_cfg.mode.value}")
    print(f"Prompt: {args.prompt}\n")

    async def on_event(ev_type: str, payload: dict[str, Any]) -> None:
        if ev_type == "trace_event":
            print(f"  [{payload['event_type']:<20}] {payload['message']}")

    res = await orchestrator.run_prompt(args.prompt, on_event=on_event)
    print("\n--- LLM Response ---")
    print(res.llm_output.strip())
    print("\n--- Turn Metrics ---")
    print(
        f"Latency: {res.total_latency_ms:.1f} ms | Saved: {res.saved_ms:.1f} ms | "
        f"Hits: {res.speculative_hits} | Misses: {res.speculative_misses} | "
        f"ASCC Throttled: {res.ascc_throttled} | Safety Blocked: {res.safety_blocked} | "
        f"Bytes Saved: {res.bytes_saved} B | Bytes Wasted: {res.bytes_wasted} B"
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    return asyncio.run(_run_demo_async(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="specnet",
        description="SPEC-NET: Speculation-Aware Cross-Layer Transport and Scheduling for Stateless MCP and A2A",
    )
    parser.add_argument("--version", action="version", version=f"specnet {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # serve
    p_serve = sub.add_parser("serve", help="Start the FastAPI control plane and interactive Web UI")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p_serve.add_argument(
        "--transport",
        choices=["emulator", "real-quic"],
        default="emulator",
        help="Transport fabric backend (default: emulator)",
    )
    p_serve.add_argument("--log-level", default="info", help="Uvicorn log level")
    p_serve.set_defaults(func=_cmd_serve)

    # bench
    p_bench = sub.add_parser("bench", help="Run the 4-baseline discrete-event paper benchmark")
    p_bench.add_argument("--seed", type=int, default=20261214, help="Deterministic RNG seed")
    p_bench.add_argument("--trials", type=int, default=4000, help="Trials per baseline")
    p_bench.add_argument("--rho", type=float, default=0.72, help="Link utilization in [0.10, 0.95]")
    p_bench.add_argument("--loss", type=float, default=0.008, help="WAN packet loss rate (0.008 = 0.8%%)")
    p_bench.add_argument("--rtt", type=float, default=22.0, help="Base WAN RTT in ms")
    p_bench.add_argument("--out", default="", help="Output directory for JSON, CSV, and PNG plots")
    p_bench.set_defaults(func=_cmd_bench)

    # demo
    p_demo = sub.add_parser("demo", help="Run a live single-turn agent demo in the terminal")
    p_demo.add_argument(
        "--prompt",
        default="Check order #4821 inventory and ETA",
        help="Prompt to execute",
    )
    p_demo.add_argument(
        "--arch",
        choices=[m.value for m in ArchitectureMode],
        default=ArchitectureMode.SPEC_NET.value,
    )
    p_demo.add_argument("--rho", type=float, default=0.72)
    p_demo.add_argument("--loss", type=float, default=0.008)
    p_demo.add_argument("--rtt", type=float, default=22.0)
    p_demo.add_argument(
        "--llm-mode",
        choices=[m.value for m in LLMBackendMode],
        default=LLMBackendMode.MOCK.value,
    )
    p_demo.add_argument("--llm-base-url", default="http://localhost:11434/v1")
    p_demo.add_argument("--llm-model", default="qwen2.5:1.5b")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    rc = args.func(args)
    sys.exit(rc)


if __name__ == "__main__":
    main()
