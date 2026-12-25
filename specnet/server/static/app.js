/* SPEC-NET Interactive Dashboard — 100% live backend-driven via REST & WebSocket */

(() => {
  const ARCH_LABELS = {
    spec_net: "SPEC-NET (QUIC + ASCC)",
    naive_speculation: "Naive Speculation (HTTP/2-TCP)",
    stateless_mcp: "Stateless MCP (HTTP/2-TCP)",
    stateful_mcp: "Stateful MCP (2025-11-25)",
  };

  const ARCH_COLORS = {
    stateful_mcp: "#64748b",
    stateless_mcp: "#1e3a8a",
    naive_speculation: "#e11d48",
    spec_net: "#0d9488",
  };

  const state = {
    architecture: "spec_net",
    rho: 0.72,
    estimated_rho: 0.72,
    loss_rate: 0.008,
    base_rtt_ms: 22.0,
    tau_star: 0.46,
    mean_latency_ms: 0,
    p99_latency_ms: 0,
    wasted_bw_pct: 0,
    hol_blocked: false,
    lastBenchmark: null,
  };

  // Live animated packet particles driven by real telemetry & trace events
  const packets = [];
  let holStallFrames = 0;
  let charts = {};

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function setWsStatus(text, cls) {
    const el = $("ws-status");
    el.textContent = text;
    el.className = `pill ${cls}`;
  }

  function updateKPIs(t) {
    state.architecture = t.architecture;
    state.rho = t.rho;
    state.estimated_rho = t.estimated_rho;
    state.loss_rate = t.loss_rate;
    state.base_rtt_ms = t.base_rtt_ms;
    state.tau_star = t.tau_star;
    state.mean_latency_ms = t.mean_latency_ms;
    state.p99_latency_ms = t.p99_latency_ms;
    state.wasted_bw_pct = t.wasted_bw_pct;
    state.hol_blocked = Boolean(t.hol_blocked);

    $("kpi-mean").textContent = `${t.mean_latency_ms.toFixed(1)} ms`;
    $("kpi-p99").textContent = `${t.p99_latency_ms.toFixed(1)} ms`;
    $("kpi-tau").textContent = t.architecture === "spec_net" ? t.tau_star.toFixed(3) : "N/A";
    $("kpi-bw").textContent = `${t.wasted_bw_pct.toFixed(2)}%`;

    const badge = $("arch-badge");
    badge.textContent = ARCH_LABELS[t.architecture] || t.architecture;
    badge.className = `pill ${t.architecture === "spec_net" ? "pill-teal" : "pill-coral"}`;
  }

  // Push configuration updates to backend
  let configDebounce = null;
  function pushConfig(extra = {}) {
    clearTimeout(configDebounce);
    configDebounce = setTimeout(async () => {
      const payload = {
        architecture: $("arch-select").value,
        rho: parseFloat($("rho-slider").value),
        loss_rate: parseFloat($("loss-slider").value),
        base_rtt_ms: parseFloat($("rtt-slider").value),
        ...extra,
      };
      try {
        const res = await fetch("/api/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (res.ok) {
          const data = await res.json();
          if (data.telemetry) updateKPIs(data.telemetry);
        }
      } catch (err) {
        console.error("Config update failed:", err);
      }
    }, 60);
  }

  // Event Timeline rendering
  function badgeForEvent(evType) {
    switch (evType) {
      case "SPECULATIVE_HIT":
        return ["badge-hit", "HIT"];
      case "ASCC_ADMITTED":
        return ["badge-admit", "ASCC ADMIT"];
      case "ASCC_THROTTLED":
        return ["badge-throttle", "THROTTLED"];
      case "SAFETY_BLOCKED":
        return ["badge-block", "SAFETY BLOCKED"];
      case "MISS_RESET_STREAM":
        return ["badge-hit", "0-RTT RESET"];
      case "MISS_TCP_DRAIN":
        return ["badge-block", "TCP DRAIN"];
      case "A2A_SSE":
        return ["badge-a2a", "A2A CLASS 1"];
      case "AUTHORITATIVE_CALL":
        return ["badge-auth", "CLASS 0 AUTH"];
      default:
        return ["badge-admit", evType];
    }
  }

  function appendTimelineEvent(ev) {
    const box = $("event-timeline");
    if (box.querySelector(".empty-state")) box.innerHTML = "";
    const [cls, label] = badgeForEvent(ev.event_type);
    const row = document.createElement("div");
    row.className = "timeline-item";
    row.innerHTML = `<span class="badge ${cls}">${label}</span><span>${escapeHtml(ev.message)}</span>`;
    box.appendChild(row);
    box.scrollTop = box.scrollHeight;

    // Spawn a real visual packet matching this cross-layer event
    spawnPacket(ev.stream_class ?? 0, ev.event_type);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  // Canvas Visualizer: 3 QUIC Lanes + ASCC Gate vs. Single HTTP/2-TCP HoL Lane
  function spawnPacket(streamClass, eventType = "FLOW") {
    const isAbort = eventType === "MISS_RESET_STREAM";
    const isBlocked = eventType === "ASCC_THROTTLED" || eventType === "SAFETY_BLOCKED";
    const colorMap = {
      0: "#38bdf8", // Class 0 Authoritative
      1: "#818cf8", // Class 1 A2A SSE
      2: isAbort ? "#fb7185" : isBlocked ? "#fbbf24" : "#2dd4bf", // Class 2 Speculative
    };
    packets.push({
      x: 52,
      lane: streamClass,
      speed: 2.6 + (1.0 - state.rho) * 2.4,
      color: colorMap[streamClass] || "#38bdf8",
      aborting: isAbort,
      blockedAtGate: isBlocked,
      yOffset: 0,
      alpha: 1.0,
      label: streamClass === 0 ? "C0" : streamClass === 1 ? "C1" : "C2",
    });
    if (packets.length > 42) packets.shift();
  }

  function startLaneAnimation() {
    const canvas = $("lane-canvas");
    const ctx = canvas.getContext("2d");
    let frame = 0;

    function draw() {
      frame += 1;
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      // Background
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, w, h);

      const isSpecNet = state.architecture === "spec_net";

      // Ambient traffic pulses scaled by real rho
      if (frame % Math.max(14, Math.round(45 - state.rho * 30)) === 0) {
        const r = Math.random();
        const lane = r < 0.42 ? 0 : r < 0.7 ? 1 : 2;
        if (lane === 2 && isSpecNet) {
          const conf = 0.25 + Math.random() * 0.72;
          const ev = conf < state.tau_star ? "ASCC_THROTTLED" : Math.random() < 0.18 ? "MISS_RESET_STREAM" : "FLOW";
          spawnPacket(2, ev);
        } else {
          spawnPacket(lane, "FLOW");
        }
      }

      // Trigger HTTP/2-TCP HoL stall visually proportional to live loss_rate
      if (!isSpecNet && holStallFrames === 0 && state.loss_rate > 0 && Math.random() < state.loss_rate * 0.9) {
        holStallFrames = 42;
      }
      if (holStallFrames > 0) holStallFrames -= 1;

      if (isSpecNet) {
        const lanes = [
          { y: 58, name: "Class 0: Authoritative MCP (Strict Priority)", color: "#38bdf8" },
          { y: 132, name: "Class 1: A2A v1.0 SSE Streams (WFQ + Signed Card)", color: "#818cf8" },
          { y: 206, name: "Class 2: Speculative MCP (Scavenger + 0-RTT Abort)", color: "#2dd4bf" },
        ];

        lanes.forEach((ln) => {
          ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
          ctx.lineWidth = 26;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(45, ln.y);
          ctx.lineTo(w - 50, ln.y);
          ctx.stroke();

          ctx.fillStyle = ln.color;
          ctx.font = "600 12px Inter, system-ui, sans-serif";
          ctx.fillText(ln.name, 52, ln.y - 19);
        });

        // ASCC Smart Gate box on Class 2
        const gateX = 365;
        ctx.fillStyle = "rgba(13, 148, 136, 0.2)";
        ctx.strokeStyle = "#14b8a6";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(gateX - 66, 178, 132, 56, 8);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#5eead4";
        ctx.font = "700 11px Inter, system-ui, sans-serif";
        ctx.fillText("ASCC SMART GATE", gateX - 54, 196);
        ctx.fillStyle = "#e2e8f0";
        ctx.font = "600 11px ui-monospace, monospace";
        ctx.fillText(`rho=${(state.rho * 100).toFixed(0)}%  tau*=${state.tau_star.toFixed(2)}`, gateX - 58, 213);
        ctx.fillStyle = "#94a3b8";
        ctx.font = "500 10px Inter, sans-serif";
        ctx.fillText("Admit iff c >= tau*", gateX - 46, 227);

        // 0-RTT RESET_STREAM Abort Exit marker
        const abortX = 720;
        ctx.strokeStyle = "#fb7185";
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(abortX, 206);
        ctx.lineTo(abortX + 35, 252);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#fb7185";
        ctx.font = "700 11px Inter, sans-serif";
        ctx.fillText("0-RTT RESET_STREAM Exit", abortX + 42, 255);

        // Advance & draw packets
        for (let i = packets.length - 1; i >= 0; i--) {
          const p = packets[i];
          const baseY = lanes[p.lane]?.y ?? 58;

          if (p.lane === 2 && p.blockedAtGate && p.x >= gateX - 72) {
            p.alpha -= 0.05;
          } else if (p.lane === 2 && p.aborting && p.x >= abortX) {
            p.x += 1.6;
            p.yOffset += 2.2;
            p.alpha -= 0.04;
          } else {
            p.x += p.speed;
          }

          ctx.globalAlpha = Math.max(0, p.alpha);
          ctx.fillStyle = p.color;
          ctx.beginPath();
          ctx.roundRect(p.x - 14, baseY + p.yOffset - 10, 28, 20, 6);
          ctx.fill();
          ctx.fillStyle = "#0f172a";
          ctx.font = "700 10px ui-monospace, monospace";
          ctx.fillText(p.label, p.x - 7, baseY + p.yOffset + 3.5);
          ctx.globalAlpha = 1.0;

          if (p.x > w - 45 || p.alpha <= 0) packets.splice(i, 1);
        }
      } else {
        // HTTP/2-over-TCP Single Shared Lane (HoL Blocking Mode)
        const y = 135;
        ctx.strokeStyle = holStallFrames > 0 ? "rgba(225, 29, 72, 0.35)" : "rgba(148, 163, 184, 0.25)";
        ctx.lineWidth = 42;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(45, y);
        ctx.lineTo(w - 50, y);
        ctx.stroke();

        ctx.fillStyle = "#f8fafc";
        ctx.font = "600 13px Inter, sans-serif";
        ctx.fillText(
          `${ARCH_LABELS[state.architecture]} — Single Shared HTTP/2-over-TCP Connection (No Stream Isolation)`,
          52,
          82
        );

        if (holStallFrames > 0) {
          ctx.fillStyle = "rgba(225, 29, 72, 0.22)";
          ctx.strokeStyle = "#fb7185";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.roundRect(520, 96, 260, 78, 10);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#fecdd3";
          ctx.font = "700 13px Inter, sans-serif";
          ctx.fillText("TCP PACKET LOSS — HoL STALL", 545, 128);
          ctx.font = "500 11px Inter, sans-serif";
          ctx.fillText("All multiplexed MCP & A2A streams frozen", 545, 150);
        }

        for (let i = packets.length - 1; i >= 0; i--) {
          const p = packets[i];
          if (holStallFrames === 0) {
            p.x += p.speed * 0.85;
          }
          ctx.fillStyle = holStallFrames > 0 ? "#fb7185" : p.color;
          ctx.beginPath();
          ctx.roundRect(p.x - 14, y - 12, 28, 24, 6);
          ctx.fill();
          ctx.fillStyle = "#0f172a";
          ctx.font = "700 10px ui-monospace, monospace";
          ctx.fillText(p.label, p.x - 7, y + 4);
          if (p.x > w - 45) packets.splice(i, 1);
        }
      }

      requestAnimationFrame(draw);
    }

    requestAnimationFrame(draw);
  }

  // WebSocket Connection
  function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/telemetry`);

    ws.onopen = () => {
      setWsStatus("Live WebSocket Connected", "pill-teal");
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "telemetry") {
          updateKPIs(msg.data);
        } else if (msg.type === "token") {
          const out = $("llm-output");
          out.textContent += msg.data.token;
          out.scrollTop = out.scrollHeight;
        } else if (msg.type === "trace_event") {
          appendTimelineEvent(msg.data);
        } else if (msg.type === "agent_done") {
          renderAgentSummaryPills(msg.data);
        }
      } catch (err) {
        console.error("WS parse error:", err);
      }
    };

    ws.onclose = () => {
      setWsStatus("Reconnecting...", "pill-amber");
      setTimeout(connectWebSocket, 1800);
    };
  }

  function renderAgentSummaryPills(d) {
    const wrap = $("agent-summary-pills");
    wrap.innerHTML = `
      <span class="pill pill-teal">Hits: ${d.speculative_hits}</span>
      <span class="pill pill-amber">Throttled: ${d.ascc_throttled}</span>
      <span class="pill pill-coral">Safety Blocked: ${d.safety_blocked}</span>
      <span class="pill pill-muted">Saved: ${d.saved_ms} ms / ${d.bytes_saved} B</span>
    `;
  }

  // Run Live Agent Turn
  async function runAgentPrompt(promptText) {
    const btn = $("run-agent-btn");
    btn.disabled = true;
    btn.textContent = "Running...";
    $("llm-output").textContent = "";
    $("event-timeline").innerHTML = "";
    $("agent-summary-pills").innerHTML = "";

    try {
      const res = await fetch("/api/agent/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: promptText }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      if (!$("llm-output").textContent.trim()) {
        $("llm-output").textContent = data.llm_output;
      }
      renderAgentSummaryPills(data);
      if (data.telemetry) updateKPIs(data.telemetry);
    } catch (err) {
      $("llm-output").textContent = `Error running agent: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Agent Turn";
    }
  }

  // Benchmark Execution & Chart Rendering
  async function runBenchmark() {
    const btn = $("run-bench-btn");
    btn.disabled = true;
    btn.textContent = "Running Simulation...";
    const trials = parseInt($("bench-trials").value, 10);

    try {
      const res = await fetch("/api/benchmark/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          seed: 20261214,
          trials,
          rho: parseFloat($("rho-slider").value),
          loss_rate: parseFloat($("loss-slider").value),
          base_rtt_ms: parseFloat($("rtt-slider").value),
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const report = await res.json();
      state.lastBenchmark = report;
      renderBenchmarkTable(report);
      renderBenchmarkCharts(report);
      $("export-json-btn").disabled = false;
      $("export-csv-btn").disabled = false;
    } catch (err) {
      console.error("Benchmark failed:", err);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run 4-Baseline Comparison";
    }
  }

  function renderBenchmarkTable(report) {
    const tbody = document.querySelector("#bench-table tbody");
    tbody.innerHTML = "";
    const order = ["stateful_mcp", "stateless_mcp", "naive_speculation", "spec_net"];
    for (const key of order) {
      const s = report.summaries[key];
      if (!s) continue;
      const tr = document.createElement("tr");
      if (key === "spec_net") tr.className = "highlight-row";
      tr.innerHTML = `
        <td>${escapeHtml(s.label)}</td>
        <td>${s.mean_ms.toFixed(1)}</td>
        <td>${s.p50_ms.toFixed(1)}</td>
        <td>${s.p95_ms.toFixed(1)}</td>
        <td>${s.p99_ms.toFixed(1)}</td>
        <td>${s.wasted_bw_pct.toFixed(2)}%</td>
        <td>${(s.spec_admission_rate * 100).toFixed(1)}%</td>
        <td>${(s.spec_hit_rate * 100).toFixed(1)}%</td>
      `;
      tbody.appendChild(tr);
    }
    $("bench-table-wrap").classList.remove("hidden");
  }

  function renderBenchmarkCharts(report) {
    if (typeof window.Chart === "undefined") {
      // Offline fallback: table already displays exact live numbers
      return;
    }
    Object.values(charts).forEach((c) => c && c.destroy());
    charts = {};

    const order = ["stateful_mcp", "stateless_mcp", "naive_speculation", "spec_net"];

    // 1. CDF Chart
    charts.cdf = new Chart($("chart-cdf"), {
      type: "line",
      data: {
        datasets: order.map((k) => ({
          label: report.summaries[k].label,
          data: report.cdf_curves[k].x.map((x, idx) => ({ x, y: report.cdf_curves[k].y[idx] })),
          borderColor: ARCH_COLORS[k],
          borderWidth: k === "spec_net" ? 3 : 2,
          pointRadius: 0,
          tension: 0.15,
        })),
      },
      options: {
        responsive: true,
        parsing: false,
        scales: {
          x: { type: "linear", title: { display: true, text: "Turn Latency (ms)" } },
          y: { min: 0, max: 1, title: { display: true, text: "CDF" } },
        },
      },
    });

    // 2. Stacked Decomposition Bar
    const labels = order.map((k) => report.summaries[k].label.split(" (")[0]);
    const components = [
      { label: "LLM Reasoning", field: "llm_ms", color: "#1e3a8a" },
      { label: "Handshake", field: "handshake_ms", color: "#64748b" },
      { label: "Network & Queue", field: "network_queue_ms", color: "#0284c7" },
      { label: "Tool Exec", field: "tool_exec_ms", color: "#0d9488" },
      { label: "HoL Loss Penalty", field: "hol_penalty_ms", color: "#e11d48" },
    ];
    charts.decomp = new Chart($("chart-decomp"), {
      type: "bar",
      data: {
        labels,
        datasets: components.map((c) => ({
          label: c.label,
          data: order.map((k) => report.summaries[k][c.field]),
          backgroundColor: c.color,
        })),
      },
      options: {
        responsive: true,
        scales: {
          x: { stacked: true },
          y: { stacked: true, title: { display: true, text: "Mean Latency (ms)" } },
        },
      },
    });

    // 3. p99 vs. Packet Loss Sweep
    charts.loss = new Chart($("chart-loss"), {
      type: "line",
      data: {
        labels: report.loss_sweep.loss_pct.map((v) => `${v}%`),
        datasets: order.map((k) => ({
          label: report.summaries[k].label,
          data: report.loss_sweep.p99_ms[k],
          borderColor: ARCH_COLORS[k],
          borderWidth: k === "spec_net" ? 3 : 2,
          tension: 0.15,
        })),
      },
      options: {
        responsive: true,
        scales: {
          x: { title: { display: true, text: "WAN Packet Loss (%)" } },
          y: { title: { display: true, text: "p99 Latency (ms)" } },
        },
      },
    });

    // 4. Wasted Speculative Bandwidth (%) across Utilization
    charts.bw = new Chart($("chart-bw"), {
      type: "line",
      data: {
        labels: report.utilization_sweep.rho.map((r) => `${Math.round(r * 100)}%`),
        datasets: [
          {
            label: "Naive Speculation (HTTP/2-TCP)",
            data: report.utilization_sweep.naive_speculation_wasted_pct,
            borderColor: "#e11d48",
            borderWidth: 2.2,
            tension: 0.15,
          },
          {
            label: "SPEC-NET (QUIC + ASCC + 0-RTT Reset)",
            data: report.utilization_sweep.spec_net_wasted_pct,
            borderColor: "#0d9488",
            borderWidth: 3,
            tension: 0.15,
          },
        ],
      },
      options: {
        responsive: true,
        scales: {
          x: { title: { display: true, text: "Link Utilization (rho)" } },
          y: { title: { display: true, text: "Wasted Speculative BW (%)" } },
        },
      },
    });
  }

  // Export Handlers
  function downloadBlob(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  // Wire Event Listeners
  window.addEventListener("DOMContentLoaded", () => {
    $("theme-toggle").addEventListener("click", () => {
      const root = document.documentElement;
      const isDark = root.getAttribute("data-theme") === "dark";
      root.setAttribute("data-theme", isDark ? "light" : "dark");
      $("theme-toggle").textContent = isDark ? "Dark Mode" : "Light Mode";
    });

    $("arch-select").addEventListener("change", () => pushConfig());
    $("llm-select").addEventListener("change", () => {
      const mode = $("llm-select").value;
      if (mode !== "mock") $("llm-config-drawer").classList.remove("hidden");
      pushConfig({ llm_mode: mode });
    });
    $("llm-config-toggle").addEventListener("click", () => {
      $("llm-config-drawer").classList.toggle("hidden");
    });
    $("llm-save-btn").addEventListener("click", () => {
      pushConfig({
        llm_mode: $("llm-select").value,
        llm_base_url: $("llm-base-url").value.trim(),
        llm_model: $("llm-model").value.trim(),
        llm_api_key: $("llm-api-key").value,
      });
      $("llm-config-drawer").classList.add("hidden");
    });

    $("rho-slider").addEventListener("input", () => {
      $("rho-val").textContent = `${Math.round(parseFloat($("rho-slider").value) * 100)}%`;
      pushConfig();
    });
    $("loss-slider").addEventListener("input", () => {
      $("loss-val").textContent = `${(parseFloat($("loss-slider").value) * 100).toFixed(1)}%`;
      pushConfig();
    });
    $("rtt-slider").addEventListener("input", () => {
      $("rtt-val").textContent = `${$("rtt-slider").value} ms`;
      pushConfig();
    });

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const prompt = btn.getAttribute("data-prompt");
        $("prompt-input").value = prompt;
        runAgentPrompt(prompt);
      });
    });

    $("agent-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runAgentPrompt($("prompt-input").value.trim());
    });

    $("run-bench-btn").addEventListener("click", runBenchmark);

    $("export-json-btn").addEventListener("click", () => {
      if (!state.lastBenchmark) return;
      downloadBlob(
        JSON.stringify(state.lastBenchmark, null, 2),
        "specnet_benchmark.json",
        "application/json"
      );
    });

    $("export-csv-btn").addEventListener("click", async () => {
      const res = await fetch("/api/benchmark/export/csv", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          seed: 20261214,
          trials: parseInt($("bench-trials").value, 10),
          rho: parseFloat($("rho-slider").value),
          loss_rate: parseFloat($("loss-slider").value),
          base_rtt_ms: parseFloat($("rtt-slider").value),
        }),
      });
      if (res.ok) {
        downloadBlob(await res.text(), "specnet_benchmark.csv", "text/csv");
      }
    });

    connectWebSocket();
    startLaneAnimation();
    // Run an initial fast 500-trial benchmark automatically so charts populate with live data
    runBenchmark();
  });
})();
