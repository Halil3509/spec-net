<div align="center">

# SPEC-NET

### Speculation-Aware Cross-Layer Transport and Scheduling for Stateless MCP and A2A Multi-Agent Fabrics

[![Paper PDF](https://img.shields.io/badge/Paper-Zenodo-b31b1b.svg?style=flat-square)](https://zenodo.org/records/25209569)
[![CI](https://img.shields.io/github/actions/workflow/status/Halil3509/spec-net/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Halil3509/spec-net/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg?style=flat-square)](pyproject.toml)
[![MCP 2026-07-28](https://img.shields.io/badge/Stateless%20MCP-2026--07--28-0d9488.svg?style=flat-square)](https://zenodo.org/records/25209569)
[![A2A v1.0](https://img.shields.io/badge/A2A-v1.0-6366f1.svg?style=flat-square)](https://zenodo.org/records/25209569)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

*Official paper, reference testbed, 4,000-trial discrete-event benchmark suite, and interactive QUIC/ASCC control plane for **"SPEC-NET: Speculation-Aware Cross-Layer Transport and Scheduling for Stateless MCP and A2A Multi-Agent Fabrics"** by **Halil İbrahim Hatun**.*

[Zenodo Preprint](https://zenodo.org/records/25209569) · [Local PDF](paper.pdf) · [Quickstart](#quickstart--reproducibility) · [Key Results](#key-empirical-results) · [Architecture](#system-architecture) · [Citation](#citation)

</div>

---

## Why SPEC-NET?

Autonomous LLM agents spend **35%–61%** of end-to-end turn latency waiting on external tool execution. Two major advances attempted to attack this critical path independently—and both hit a Layer-4 wall:

1. **Stateless MCP (`2026-07-28`)** removed sticky `Mcp-Session-Id` pinning and introduced wire-visible `Mcp-Method` / `Mcp-Name` headers, yet running over HTTP/2-over-TCP leaves every tool call in serial lockstep behind token decoding and exposed to **TCP Head-of-Line (HoL) blocking**.
2. **Network-Oblivious Speculation** overlaps predicted tool calls with LLM decoding, lowering median latency ($p_{50}$) on idle links—but under realistic WAN load ($\rho \ge 0.65$), mispredicted speculative bursts trigger **Speculative Congestion Collapse**, inflating $p_{99}$ tail latency by **+32.5%** over purely serial execution (the *Median-vs-Tail Paradox*).

**SPEC-NET** closes this gap with a thin, backward-compatible Layer-7/Layer-4 cross-layer shim coupling Stateless MCP routing headers with **QUIC/HTTP3 (RFC 9000)** multi-stream priority isolation and closed-loop congestion control:

- **-39.8% $p_{99}$ tail latency** vs. network-oblivious speculation (`535.53 ms → 322.29 ms`)
- **-20.3% $p_{99}$ tail latency** vs. serial Stateless MCP (`404.30 ms → 322.29 ms`) and **-29.6%** vs. Stateful MCP (`457.97 ms → 322.29 ms`)
- **0.0 ms $p_{99}$ drift** across `0%–3%` WAN packet loss (flat at `314.42 ms`), eliminating TCP HoL tail spikes
- **-87.1% wasted speculative bandwidth** at $\rho = 0.72$ (`24.49% → 3.15%`) and **-99.96%** at $\rho = 0.90$ (`24.59% → 0.01%`)
- **Zero API keys or GPU required** to launch the interactive FastAPI/WebSocket control plane and reproduce all paper benchmarks deterministically

---

## System Architecture

```mermaid
flowchart LR
    LLM["Streaming LLM<br/>(Calibrated Mock / Ollama / OpenAI)"] -->|Live Tokens| Pred["Layer-7 Pattern Predictor<br/>& Divergence Detector"]
    Pred -->|Candidate Tool + c| Gate{"Read-Only Safety Gate<br/>& ASCC Smart Gate<br/>c >= tau*(rho)"}
    Gate -->|Mutating Tool| Block["403 SpeculativeMutationBlocked<br/>+ Security Audit Log"]
    Gate -->|c < tau*| Throttle["THROTTLED_BY_ASCC"]
    Gate -->|Admitted| C2["QUIC Class 2 (Scavenger)<br/>Speculative MCP + 0-RTT RESET_STREAM"]
    LLM -->|Authoritative Commit| C0["QUIC Class 0 (Strict Priority)<br/>Stateless MCP + Token Bucket"]
    A2A["A2A v1.0 Peer Agent<br/>HMAC-SHA256 Signed Card"] -->|SSE Progress| C1["QUIC Class 1 (WFQ)<br/>A2A v1.0 Peer Streams"]
    C0 --> Fabric["QUIC/HTTP3 Transport Fabric"]
    C1 --> Fabric
    C2 --> Fabric
    Fabric -->|RTT Inflation + ECN-CE| Gate
```

### Four Core Mechanisms

1. **Two-Tier Stateless MCP Wire Framing & Read-Only Safety Gate**
   Extends SEP-2243 (`Mcp-Method`, `Mcp-Name`) with non-breaking HTTP/3 headers for $O(1)$ transport classification without JSON parsing:
   ```http
   POST /mcp HTTP/3
   Mcp-Method: tools/call
   Mcp-Name: query_inventory_db
   Mcp-Priority: speculative          # {authoritative | speculative}
   Mcp-Confidence: 0.84               # Calibrated probability c in [0, 1]
   Mcp-Idempotency-Key: req-9f3a1c    # Guards against duplicate side effects
   ```
   Any `Mcp-Priority: speculative` call targeting a state-mutating tool (`read_only=False`, e.g., `issue_refund`, `reroute_shipment`) is unconditionally rejected with **`403 SpeculativeMutationBlocked`** and recorded in an auditable security trail.

2. **Three-Class QUIC/HTTP3 Stream Isolation**
   - **Class 0 (Strict Priority):** Authoritative Stateless MCP calls protected by a per-tenant token-bucket policer (anti-priority-spoofing).
   - **Class 1 (Weighted Fair Queueing):** Horizontal A2A v1.0 SSE peer tasks gated by HMAC-SHA256 Signed Agent Cards (`/.well-known/agent-card.json`).
   - **Class 2 (Scavenger):** Read-only speculative MCP calls isolated from authoritative traffic so mispredictions cannot starve critical-path streams.

3. **Adaptive Speculation-Congestion Control (ASCC)**
   An EWMA closed-loop admission controller that maps real-time RTT inflation and ECN-CE marking into a dynamic confidence threshold:
   $$\tau^*(\rho) = \min\!\left(0.95,\; \tau_0 + \alpha \left(\frac{\rho}{1 - \rho}\right)^\gamma\right)$$
   automatically throttling low-confidence speculation as link utilization $\rho$ climbs.

4. **0-RTT Stream Preemption (`RESET_STREAM`)**
   Immediately upon LLM token divergence, SPEC-NET emits a QUIC `RESET_STREAM` (`0x010c`) frame to abort in-flight mispredicted calls on the wire before response payload transmission.

---

## Key Empirical Results

Paired discrete-event evaluation (`SEED=20261214`, $N = 4{,}000$ trials, $\rho = 0.72$, WAN loss $= 0.8\%$). Exact outputs are stored in [`results/benchmark_summary.csv`](results/benchmark_summary.csv) and [`results/benchmark_results.json`](results/benchmark_results.json).

| Architecture | Mean (ms) | $p_{50}$ (ms) | $p_{95}$ (ms) | $p_{99}$ (ms) | $\Delta p_{99}$ vs. Naive | Wasted BW (%) | Key Behavioral Invariant |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Stateful MCP (HTTP/2-TCP) | 319.61 | 314.86 | 400.40 | 457.97 | -14.5% | 0.00% | Session pinning + cold `initialize` handshake |
| Stateless MCP (HTTP/2-TCP) | 277.41 | 273.39 | 353.48 | 404.30 | -24.5% | 0.00% | Zero handshake, serial execution + TCP HoL loss |
| Naive Speculation (HTTP/2-TCP) | 281.35 | 257.98 | 441.69 | 535.53 | 0.0% | 24.49% | **Median-vs-Tail Paradox:** lower $p_{50}$, severe $p_{99}$ collapse |
| **SPEC-NET (QUIC + ASCC)** | **203.66** | **196.53** | **283.92** | **322.29** | **-39.8%** | **3.15%** | **Full-CDF dominance; 0.0 ms $p_{99}$ drift across 0–3% loss** |

### Publication Figures

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/fig1_latency_cdf.png" alt="Turn Latency CDF" width="100%" /><br />
      <sub><b>Fig. 1 — End-to-End Turn Latency CDF</b> (&rho; = 0.72, loss = 0.8%, N = 4,000)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/fig2_decomposition.png" alt="Critical-Path Latency Decomposition" width="100%" /><br />
      <sub><b>Fig. 2 — Critical-Path Latency Decomposition</b> (Handshake, Queue, Tool, HoL)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/fig3_loss_sweep.png" alt="Tail Latency Under WAN Packet Loss" width="100%" /><br />
      <sub><b>Fig. 3 — Tail Latency Resilience Under WAN Loss</b> (0%–3% loss, 0.0 ms drift)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/fig4_wasted_bandwidth.png" alt="Wasted Speculative Bandwidth vs Utilization" width="100%" /><br />
      <sub><b>Fig. 4 — Wasted Speculative Bandwidth vs. Utilization</b> (-99.96% at &rho; = 0.90)</sub>
    </td>
  </tr>
</table>

---

## Quickstart & Reproducibility

### 1. Install & Launch the Interactive Control Plane (Zero API Keys)

```bash
git clone https://github.com/Halil3509/spec-net.git
cd spec-net
pip install -e .
specnet serve --port 8000
```

Open **`http://127.0.0.1:8000`** to explore the live telemetry dashboard:
- Drag **Link Utilization ($\rho$)**, **WAN Packet Loss**, and **Base RTT** sliders to watch the 3 QUIC classes, ASCC threshold $\tau^*(\rho)$, and HTTP/2-TCP HoL blocking respond live over WebSocket (`/ws/telemetry`).
- Run one-click scenarios in the **Interactive Playground**: speculative hit, LLM divergence + 0-RTT `RESET_STREAM` + A2A SSE escalation, and `403 SpeculativeMutationBlocked` safety-gate enforcement.
- Trigger the 4-baseline benchmark and export CSV/JSON directly from the UI.

### 2. Reproduce All Paper Benchmarks & Figures

```bash
specnet bench --seed 20261214 --trials 4000 --out results/
```

This deterministically regenerates `benchmark_summary.csv`, `benchmark_results.json`, and all four publication figures (`fig1`–`fig4`).

### 3. Single-Turn CLI Demo

```bash
specnet demo --prompt "Investigate delayed order #9012 and trigger A2A logistics escalation"
```

### 4. Local LLM (Ollama) or OpenAI-Compatible Backend

SPEC-NET defaults to a **Calibrated Mock LLM** (100% deterministic, zero GPU). To run live token-by-token speculative prediction with a local model:

```bash
ollama pull qwen2.5:1.5b
specnet demo --llm-mode ollama --llm-model qwen2.5:1.5b
```

You can also switch between Mock, Ollama, and any OpenAI-compatible endpoint (`vLLM`, `llama.cpp`, OpenAI) inside the Web UI config drawer.

### 5. Optional Real Loopback QUIC/HTTP3 Transport (`aioquic`)

To exercise genuine UDP/QUIC streams and `RESET_STREAM` frames over localhost:

```bash
pip install -e ".[quic]"
specnet serve --transport real-quic
```

### 6. Docker

```bash
docker build -t spec-net .
docker run -p 8000:8000 spec-net
```

---

## Repository Structure

```text
spec-net/
├── paper.pdf                          # Full research paper (PDF)
├── pyproject.toml                     # Package metadata, CLI entrypoint, ruff/mypy/pytest config
├── Dockerfile                         # Containerized SPEC-NET control plane
├── CITATION.cff                       # Machine-readable citation metadata
├── results/                           # Deterministic benchmark outputs & publication figures
│   ├── benchmark_summary.csv
│   ├── benchmark_results.json
│   └── fig1..fig4_*.png
├── specnet/
│   ├── cli.py                         # `specnet serve | bench | demo` CLI
│   ├── core/
│   │   ├── ascc.py                    # Adaptive Speculation-Congestion Control (EWMA + tau*(rho))
│   │   ├── security.py                # Read-Only Safety Gate, Token-Bucket Policer, HMAC-SHA256 signing
│   │   └── types.py                   # Wire headers, telemetry records, audit events
│   ├── transport/
│   │   ├── base.py                    # Abstract 3-class transport interface
│   │   ├── emulator.py                # Discrete-event QUIC/HTTP3 vs. HTTP/2-TCP emulator
│   │   └── quic_real.py               # Optional real loopback QUIC/HTTP3 via aioquic
│   ├── mcp/
│   │   ├── registry.py                # Stateless MCP tool registry with read_only & idempotency metadata
│   │   └── demo_tools.py              # Read-only & mutating demo tools
│   ├── a2a/
│   │   ├── agent_card.py              # Signed A2A v1.0 Agent Card (/.well-known/agent-card.json)
│   │   └── peer_agent.py              # Horizontal A2A peer agent with SSE task streaming
│   ├── predictor/
│   │   ├── pattern_predictor.py       # Layer-7 streaming pattern predictor & divergence detector
│   │   └── llm_backend.py             # Calibrated Mock, Ollama, and OpenAI-compatible streaming clients
│   ├── sim/
│   │   └── paper_benchmark.py         # 4,000-trial paired benchmark & matplotlib figure generator
│   └── server/
│       ├── app.py                     # FastAPI REST + WebSocket (/ws/telemetry) + A2A SSE endpoints
│       ├── orchestrator.py            # End-to-end speculative turn orchestrator
│       └── static/                    # Interactive browser control plane (HTML/CSS/JS)
└── tests/                             # Unit & integration test suite (ASCC, security, transport, predictor, API)
```

---

## Development & Verification

```bash
pip install -e ".[dev]"
ruff check specnet tests
mypy specnet
pytest -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and [SECURITY.md](SECURITY.md) for vulnerability reporting.

---

## Citation

If you use SPEC-NET in your research or engineering work, please cite:

```bibtex
@misc{hatun2026specnet,
  title     = {SPEC-NET: Speculation-Aware Cross-Layer Transport and Scheduling for Stateless MCP and A2A Multi-Agent Fabrics},
  author    = {Hatun, Halil {\.I}brahim},
  year      = {2026},
  publisher = {Zenodo},
  url       = {https://zenodo.org/records/25209569}
}
```

You can also use GitHub's **"Cite this repository"** button powered by [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
