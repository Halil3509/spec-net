"""Exact 4,000-trial discrete-event paper reproduction (SEED=20261214) & matplotlib plots.

Produces all 4 core analyses from the SPEC-NET paper:
1. End-to-End Turn Latency CDF (all 4 baselines)
2. Critical-Path Latency Decomposition (LLM, Handshake, Network/Queue, Tool Exec, HoL Loss)
3. p99 Tail Latency vs. WAN Packet Loss Sweep (0.0% - 3.0%)
4. Wasted Speculative Bandwidth (%) across Link Utilization (0.20 - 0.95)
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from specnet.core.ascc import ASCCConfig, compute_tau_star
from specnet.core.types import ArchitectureMode
from specnet.transport.emulator import simulate_architecture_trials

ARCH_ORDER: list[ArchitectureMode] = [
    ArchitectureMode.STATEFUL_MCP,
    ArchitectureMode.STATELESS_MCP,
    ArchitectureMode.NAIVE_SPECULATION,
    ArchitectureMode.SPEC_NET,
]

ARCH_LABELS: dict[ArchitectureMode, str] = {
    ArchitectureMode.STATEFUL_MCP: "Stateful MCP (HTTP/2-TCP)",
    ArchitectureMode.STATELESS_MCP: "Stateless MCP (HTTP/2-TCP)",
    ArchitectureMode.NAIVE_SPECULATION: "Naive Speculation (HTTP/2-TCP)",
    ArchitectureMode.SPEC_NET: "SPEC-NET (QUIC + ASCC)",
}

ARCH_COLORS: dict[ArchitectureMode, str] = {
    ArchitectureMode.STATEFUL_MCP: "#64748b",
    ArchitectureMode.STATELESS_MCP: "#1e3a8a",
    ArchitectureMode.NAIVE_SPECULATION: "#e11d48",
    ArchitectureMode.SPEC_NET: "#0d9488",
}


@dataclass
class ArchitectureSummary:
    architecture: str
    label: str
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    llm_ms: float
    handshake_ms: float
    network_queue_ms: float
    tool_exec_ms: float
    hol_penalty_ms: float
    wasted_bw_pct: float
    spec_admission_rate: float
    spec_hit_rate: float


@dataclass
class BenchmarkReport:
    seed: int
    trials: int
    rho: float
    loss_rate: float
    base_rtt_ms: float
    tau_star: float
    summaries: dict[str, ArchitectureSummary]
    cdf_curves: dict[str, dict[str, list[float]]]
    loss_sweep: dict[str, Any]
    utilization_sweep: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "trials": self.trials,
            "rho": self.rho,
            "loss_rate": self.loss_rate,
            "base_rtt_ms": self.base_rtt_ms,
            "tau_star": self.tau_star,
            "summaries": {k: asdict(v) for k, v in self.summaries.items()},
            "cdf_curves": self.cdf_curves,
            "loss_sweep": self.loss_sweep,
            "utilization_sweep": self.utilization_sweep,
        }


def _compute_cdf_points(values: np.ndarray, num_points: int = 80) -> dict[str, list[float]]:
    quantiles = np.linspace(0.01, 0.995, num_points)
    xs = np.quantile(values, quantiles)
    return {
        "x": [round(float(v), 2) for v in xs],
        "y": [round(float(q), 4) for q in quantiles],
    }


def run_paper_benchmark(
    *,
    seed: int = 20261214,
    trials: int = 4000,
    rho: float = 0.72,
    loss_rate: float = 0.008,
    base_rtt_ms: float = 22.0,
    ascc_config: ASCCConfig | None = None,
) -> BenchmarkReport:
    """Execute the full 4-baseline SPEC-NET benchmark and sensitivity sweeps."""
    cfg = ascc_config or ASCCConfig()
    summaries: dict[str, ArchitectureSummary] = {}
    cdf_curves: dict[str, dict[str, list[float]]] = {}

    for arch in ARCH_ORDER:
        res = simulate_architecture_trials(
            arch,
            trials=trials,
            rho=rho,
            loss_rate=loss_rate,
            base_rtt_ms=base_rtt_ms,
            seed=seed,
            ascc_config=cfg,
        )
        total = res["total_ms"]
        useful_sum = float(np.sum(res["bytes_useful"]))
        wasted_sum = float(np.sum(res["bytes_wasted"]))
        wasted_pct = 100.0 * wasted_sum / max(1.0, useful_sum + wasted_sum)

        summaries[arch.value] = ArchitectureSummary(
            architecture=arch.value,
            label=ARCH_LABELS[arch],
            mean_ms=round(float(np.mean(total)), 2),
            p50_ms=round(float(np.percentile(total, 50)), 2),
            p95_ms=round(float(np.percentile(total, 95)), 2),
            p99_ms=round(float(np.percentile(total, 99)), 2),
            llm_ms=round(float(np.mean(res["llm_ms"])), 2),
            handshake_ms=round(float(np.mean(res["handshake_ms"])), 2),
            network_queue_ms=round(float(np.mean(res["network_queue_ms"])), 2),
            tool_exec_ms=round(float(np.mean(res["tool_exec_ms"])), 2),
            hol_penalty_ms=round(float(np.mean(res["hol_penalty_ms"])), 2),
            wasted_bw_pct=round(wasted_pct, 2),
            spec_admission_rate=round(float(np.mean(res["spec_admitted"])), 4),
            spec_hit_rate=round(float(np.mean(res["spec_hit"])), 4),
        )
        cdf_curves[arch.value] = _compute_cdf_points(total)

    # Sweep 1: p99 vs. WAN Packet Loss (0.0% to 3.0%)
    sweep_trials = min(trials, 2000)
    loss_grid = [0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030]
    loss_sweep_series: dict[str, list[float]] = {a.value: [] for a in ARCH_ORDER}
    for lp in loss_grid:
        for arch in ARCH_ORDER:
            res = simulate_architecture_trials(
                arch,
                trials=sweep_trials,
                rho=rho,
                loss_rate=lp,
                base_rtt_ms=base_rtt_ms,
                seed=seed,
                ascc_config=cfg,
            )
            loss_sweep_series[arch.value].append(round(float(np.percentile(res["total_ms"], 99)), 2))

    # Sweep 2: Wasted Speculative Bandwidth (%) across Link Utilization (0.20 to 0.95)
    rho_grid = [0.20, 0.35, 0.50, 0.65, 0.72, 0.80, 0.85, 0.90, 0.95]
    bw_naive: list[float] = []
    bw_specnet: list[float] = []
    tau_curve: list[float] = []
    for r_val in rho_grid:
        tau_curve.append(round(compute_tau_star(r_val, cfg), 4))
        for arch, bucket in [
            (ArchitectureMode.NAIVE_SPECULATION, bw_naive),
            (ArchitectureMode.SPEC_NET, bw_specnet),
        ]:
            res = simulate_architecture_trials(
                arch,
                trials=sweep_trials,
                rho=r_val,
                loss_rate=loss_rate,
                base_rtt_ms=base_rtt_ms,
                seed=seed,
                ascc_config=cfg,
            )
            useful = float(np.sum(res["bytes_useful"]))
            wasted = float(np.sum(res["bytes_wasted"]))
            bucket.append(round(100.0 * wasted / max(1.0, useful + wasted), 2))

    return BenchmarkReport(
        seed=seed,
        trials=trials,
        rho=rho,
        loss_rate=loss_rate,
        base_rtt_ms=base_rtt_ms,
        tau_star=round(compute_tau_star(rho, cfg), 4),
        summaries=summaries,
        cdf_curves=cdf_curves,
        loss_sweep={
            "loss_pct": [round(lp * 100.0, 2) for lp in loss_grid],
            "p99_ms": loss_sweep_series,
        },
        utilization_sweep={
            "rho": rho_grid,
            "tau_star": tau_curve,
            "naive_speculation_wasted_pct": bw_naive,
            "spec_net_wasted_pct": bw_specnet,
        },
    )


def export_benchmark_artifacts(report: BenchmarkReport, out_dir: str | Path) -> dict[str, Path]:
    """Write JSON report, CSV summary table, and 4 publication-quality matplotlib PNG figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. JSON
    json_path = out / "benchmark_results.json"
    json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    paths["json"] = json_path

    # 2. CSV
    csv_path = out / "benchmark_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "architecture",
                "label",
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "wasted_bw_pct",
                "spec_admission_rate",
                "spec_hit_rate",
            ]
        )
        for arch in ARCH_ORDER:
            s = report.summaries[arch.value]
            writer.writerow(
                [
                    s.architecture,
                    s.label,
                    s.mean_ms,
                    s.p50_ms,
                    s.p95_ms,
                    s.p99_ms,
                    s.wasted_bw_pct,
                    s.spec_admission_rate,
                    s.spec_hit_rate,
                ]
            )
    paths["csv"] = csv_path

    # 3. Figure 1: End-to-End Turn Latency CDF
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for arch in ARCH_ORDER:
        curve = report.cdf_curves[arch.value]
        lw = 2.6 if arch == ArchitectureMode.SPEC_NET else 1.8
        ax.plot(curve["x"], curve["y"], label=ARCH_LABELS[arch], color=ARCH_COLORS[arch], linewidth=lw)
    ax.axhline(0.99, color="#94a3b8", linestyle="--", linewidth=1.0, label="p99")
    ax.set_xlabel("End-to-End Agent Turn Latency (ms)")
    ax.set_ylabel("Cumulative Probability (CDF)")
    ax.set_title(f"Turn Latency CDF (rho={report.rho:.2f}, loss={report.loss_rate*100:.1f}%, N={report.trials})")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)
    fig1_path = out / "fig1_latency_cdf.png"
    fig.tight_layout()
    fig.savefig(fig1_path)
    plt.close(fig)
    paths["fig1_cdf"] = fig1_path

    # 4. Figure 2: Critical-Path Latency Decomposition
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    labels = [ARCH_LABELS[a].replace(" (", "\n(") for a in ARCH_ORDER]
    x = np.arange(len(ARCH_ORDER))
    comp_specs = [
        ("LLM Reasoning", "llm_ms", "#1e3a8a"),
        ("Session Handshake", "handshake_ms", "#64748b"),
        ("Network & Queue", "network_queue_ms", "#0284c7"),
        ("Tool Execution", "tool_exec_ms", "#0d9488"),
        ("HoL Loss Penalty", "hol_penalty_ms", "#e11d48"),
    ]
    bottom = np.zeros(len(ARCH_ORDER))
    for comp_name, field_name, color in comp_specs:
        vals = np.array([getattr(report.summaries[a.value], field_name) for a in ARCH_ORDER])
        ax.bar(x, vals, bottom=bottom, label=comp_name, color=color, width=0.55)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean Latency (ms)")
    ax.set_title("Critical-Path Latency Decomposition")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    fig2_path = out / "fig2_decomposition.png"
    fig.tight_layout()
    fig.savefig(fig2_path)
    plt.close(fig)
    paths["fig2_decomp"] = fig2_path

    # 5. Figure 3: p99 vs. WAN Packet Loss Sweep
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    loss_pct = report.loss_sweep["loss_pct"]
    for arch in ARCH_ORDER:
        lw = 2.6 if arch == ArchitectureMode.SPEC_NET else 1.8
        ax.plot(
            loss_pct,
            report.loss_sweep["p99_ms"][arch.value],
            marker="o",
            markersize=4.5,
            label=ARCH_LABELS[arch],
            color=ARCH_COLORS[arch],
            linewidth=lw,
        )
    ax.set_xlabel("WAN Packet Loss (%)")
    ax.set_ylabel("p99 Tail Latency (ms)")
    ax.set_title("Tail Latency Resilience Under WAN Packet Loss (0% - 3%)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)
    fig3_path = out / "fig3_loss_sweep.png"
    fig.tight_layout()
    fig.savefig(fig3_path)
    plt.close(fig)
    paths["fig3_loss"] = fig3_path

    # 6. Figure 4: Wasted Speculative Bandwidth across Utilization
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    rhos = report.utilization_sweep["rho"]
    ax.plot(
        rhos,
        report.utilization_sweep["naive_speculation_wasted_pct"],
        marker="s",
        label="Naive Speculation (HTTP/2-TCP)",
        color="#e11d48",
        linewidth=2.0,
    )
    ax.plot(
        rhos,
        report.utilization_sweep["spec_net_wasted_pct"],
        marker="o",
        label="SPEC-NET (QUIC + ASCC + 0-RTT Reset)",
        color="#0d9488",
        linewidth=2.6,
    )
    ax.set_xlabel("Link Utilization (rho)")
    ax.set_ylabel("Wasted Speculative Bandwidth (%)")
    ax.set_title("Wasted Speculative Bandwidth vs. Link Utilization")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig4_path = out / "fig4_wasted_bandwidth.png"
    fig.tight_layout()
    fig.savefig(fig4_path)
    plt.close(fig)
    paths["fig4_bw"] = fig4_path

    return paths
