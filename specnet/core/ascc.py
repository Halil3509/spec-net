"""Adaptive Speculation-Congestion Control (ASCC) closed-loop controller.

Implements:
- EWMA utilization estimator rho_hat(t) driven by RTT inflation & ECN-CE marking fraction
- Dynamic admission threshold:
    tau*(rho) = min(tau_max, tau_0 + alpha * (rho / (1 - rho)) ** gamma)
- Net expected utility:
    U(c, rho) = c * Delta_L - (1 - c) * lambda_spec * dQ(rho)/drho
"""

from __future__ import annotations

from dataclasses import dataclass

from specnet.core.types import ASCCDecision


@dataclass(slots=True)
class ASCCConfig:
    """Calibrated parameters for the ASCC admission controller."""

    tau_0: float = 0.25
    alpha: float = 0.085
    gamma: float = 0.95
    tau_max: float = 0.95
    ewma_beta: float = 0.25
    delta_l_ms: float = 95.0
    lambda_spec: float = 12.0
    queue_scale_ms: float = 15.0
    rho_ceiling: float = 0.98


def _clamp_rho(rho: float, ceiling: float = 0.98) -> float:
    return max(0.0, min(ceiling, float(rho)))


def compute_tau_star(rho: float, config: ASCCConfig | None = None) -> float:
    """Compute the ASCC dynamic admission threshold tau*(rho) in [tau_0, tau_max]."""
    cfg = config or ASCCConfig()
    r = _clamp_rho(rho, cfg.rho_ceiling)
    if r <= 0.0:
        return cfg.tau_0
    ratio = r / max(1e-6, 1.0 - r)
    tau = cfg.tau_0 + cfg.alpha * (ratio**cfg.gamma)
    return float(min(cfg.tau_max, max(cfg.tau_0, tau)))


def compute_queue_sensitivity(rho: float, config: ASCCConfig | None = None) -> float:
    """Derivative dQ(rho)/drho for an M/M/1 queueing model: scale / (1 - rho)^2."""
    cfg = config or ASCCConfig()
    r = _clamp_rho(rho, cfg.rho_ceiling)
    denom = max(1e-4, 1.0 - r)
    return float(cfg.queue_scale_ms / (denom * denom))


def compute_expected_utility(
    confidence: float,
    rho: float,
    config: ASCCConfig | None = None,
) -> float:
    """Net expected utility U(c, rho) = c * Delta_L - (1 - c) * lambda_spec * dQ/drho."""
    cfg = config or ASCCConfig()
    c = max(0.0, min(1.0, float(confidence)))
    dq_drho = compute_queue_sensitivity(rho, cfg)
    return float(c * cfg.delta_l_ms - (1.0 - c) * cfg.lambda_spec * dq_drho)


class ASCCController:
    """Closed-loop controller tracking instantaneous utilization and gating Class 2 speculation."""

    def __init__(self, config: ASCCConfig | None = None, initial_rho: float = 0.72) -> None:
        self.config = config or ASCCConfig()
        self._estimated_rho: float = _clamp_rho(initial_rho, self.config.rho_ceiling)
        self._smoothed_rtt_inflation: float = 0.0
        self._smoothed_ecn_ce: float = 0.0

    @property
    def estimated_rho(self) -> float:
        return self._estimated_rho

    @property
    def current_threshold(self) -> float:
        return compute_tau_star(self._estimated_rho, self.config)

    def reset(self, rho: float = 0.72) -> None:
        self._estimated_rho = _clamp_rho(rho, self.config.rho_ceiling)
        self._smoothed_rtt_inflation = 0.0
        self._smoothed_ecn_ce = 0.0

    def set_rho_estimate(self, rho: float) -> float:
        """Directly update EWMA utilization estimate from known link load."""
        target = _clamp_rho(rho, self.config.rho_ceiling)
        beta = self.config.ewma_beta
        self._estimated_rho = _clamp_rho(
            (1.0 - beta) * self._estimated_rho + beta * target,
            self.config.rho_ceiling,
        )
        return self._estimated_rho

    def observe_network(
        self,
        observed_rtt_ms: float,
        base_rtt_ms: float,
        ecn_ce_fraction: float = 0.0,
        explicit_rho: float | None = None,
    ) -> float:
        """Update rho_hat(t) via EWMA from RTT inflation and ECN-CE marking fraction."""
        beta = self.config.ewma_beta
        base = max(1.0, base_rtt_ms)
        inflation = max(0.0, (observed_rtt_ms - base) / base)
        ecn = max(0.0, min(1.0, ecn_ce_fraction))

        self._smoothed_rtt_inflation = (1.0 - beta) * self._smoothed_rtt_inflation + beta * inflation
        self._smoothed_ecn_ce = (1.0 - beta) * self._smoothed_ecn_ce + beta * ecn

        # Map RTT inflation (M/M/1 queueing delay proxy) and ECN-CE into [0, rho_ceiling]
        rho_from_rtt = self._smoothed_rtt_inflation / (1.0 + self._smoothed_rtt_inflation)
        rho_from_ecn = min(self.config.rho_ceiling, 0.50 + 0.48 * self._smoothed_ecn_ce) if ecn > 0 else 0.0
        inferred = max(rho_from_rtt, rho_from_ecn)

        if explicit_rho is not None:
            # Blend explicit transport-reported load with observed congestion signals
            target = 0.7 * _clamp_rho(explicit_rho, self.config.rho_ceiling) + 0.3 * max(
                inferred, _clamp_rho(explicit_rho, self.config.rho_ceiling)
            )
        else:
            target = inferred

        self._estimated_rho = _clamp_rho(
            (1.0 - beta) * self._estimated_rho + beta * target,
            self.config.rho_ceiling,
        )
        return self._estimated_rho

    def evaluate(
        self,
        confidence: float,
        *,
        read_only: bool = True,
        idempotent: bool = True,
        rho_override: float | None = None,
    ) -> ASCCDecision:
        """Decide whether a Class 2 speculative tool call should be admitted."""
        c = max(0.0, min(1.0, float(confidence)))
        rho = _clamp_rho(
            self._estimated_rho if rho_override is None else rho_override,
            self.config.rho_ceiling,
        )
        tau = compute_tau_star(rho, self.config)
        utility = compute_expected_utility(c, rho, self.config)

        if not (read_only and idempotent):
            return ASCCDecision(
                admitted=False,
                confidence=c,
                threshold=tau,
                estimated_rho=rho,
                expected_utility=utility,
                reason="SAFETY_BLOCKED_MUTATING",
            )

        if c >= tau:
            return ASCCDecision(
                admitted=True,
                confidence=c,
                threshold=tau,
                estimated_rho=rho,
                expected_utility=utility,
                reason="ASCC_ADMITTED",
            )

        return ASCCDecision(
            admitted=False,
            confidence=c,
            threshold=tau,
            estimated_rho=rho,
            expected_utility=utility,
            reason="THROTTLED_BY_ASCC",
        )
