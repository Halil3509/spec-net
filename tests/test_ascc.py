"""Unit tests for Adaptive Speculation-Congestion Control (ASCC)."""

from __future__ import annotations

import pytest

from specnet.core.ascc import (
    ASCCConfig,
    ASCCController,
    compute_expected_utility,
    compute_tau_star,
)


def test_tau_star_bounds_and_monotonicity() -> None:
    cfg = ASCCConfig()
    rhos = [0.0, 0.1, 0.25, 0.5, 0.72, 0.85, 0.90, 0.95, 0.98]
    taus = [compute_tau_star(r, cfg) for r in rhos]

    assert taus[0] == pytest.approx(cfg.tau_0)
    assert all(cfg.tau_0 <= t <= cfg.tau_max for t in taus)
    # Strictly non-decreasing with utilization
    for prev, curr in zip(taus, taus[1:], strict=False):
        assert curr >= prev
    # High utilization must drive threshold up near tau_max to prevent congestion collapse
    assert compute_tau_star(0.90, cfg) >= 0.90
    assert compute_tau_star(0.95, cfg) == pytest.approx(cfg.tau_max)


def test_expected_utility_decreases_under_congestion() -> None:
    u_low = compute_expected_utility(confidence=0.70, rho=0.30)
    u_mid = compute_expected_utility(confidence=0.70, rho=0.72)
    u_high = compute_expected_utility(confidence=0.70, rho=0.92)
    assert u_low > u_mid > u_high
    assert u_high < 0.0


def test_ascc_controller_admission_and_throttling() -> None:
    ctrl = ASCCController(initial_rho=0.72)
    # At rho=0.72, tau* ~ 0.46
    d_high = ctrl.evaluate(confidence=0.82, read_only=True, idempotent=True)
    assert d_high.admitted is True
    assert d_high.reason == "ASCC_ADMITTED"

    d_low = ctrl.evaluate(confidence=0.30, read_only=True, idempotent=True)
    assert d_low.admitted is False
    assert d_low.reason == "THROTTLED_BY_ASCC"

    # Mutating tool must always be blocked regardless of high confidence
    d_mut = ctrl.evaluate(confidence=0.99, read_only=False, idempotent=False)
    assert d_mut.admitted is False
    assert d_mut.reason == "SAFETY_BLOCKED_MUTATING"


def test_ascc_ewma_reacts_to_rtt_inflation_and_ecn() -> None:
    ctrl = ASCCController(initial_rho=0.30)
    initial_tau = ctrl.current_threshold
    for _ in range(10):
        ctrl.observe_network(observed_rtt_ms=110.0, base_rtt_ms=22.0, ecn_ce_fraction=0.6)
    assert ctrl.estimated_rho > 0.70
    assert ctrl.current_threshold > initial_tau
