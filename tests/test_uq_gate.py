"""Unit tests for Level-5 Gauss-Legendre Stochastic Collocation & Legendre gPC Sobol UQ."""

import math

import pytest

from sciagent.uq_gate import (
    UQSample,
    analyze_2d_gauss_legendre_uq,
    gauss_legendre_tensor_2d,
)


def test_ishigami_like_polynomial_exact_mean_variance_and_sobol() -> None:
    # q(xi1, xi2) = 10 + 3*xi1 + 1*xi2 + 2*xi1*xi2 for xi1, xi2 ~ Uniform(-1, 1)
    # Exact mean = 10
    # Var(3*xi1) = 9/3 = 3; Var(1*xi2) = 1/3; Var(2*xi1*xi2) = 4/9
    # Total var = 3 + 1/3 + 4/9 = 34/9
    nodes = gauss_legendre_tensor_2d(5)
    samples = [
        UQSample(xi1=x1, xi2=x2, prob_weight=w, qoi=10.0 + 3.0 * x1 + 1.0 * x2 + 2.0 * x1 * x2)
        for x1, x2, w in nodes
    ]
    low_nodes = gauss_legendre_tensor_2d(3)
    low_samples = [
        UQSample(xi1=x1, xi2=x2, prob_weight=w, qoi=10.0 + 3.0 * x1 + 1.0 * x2 + 2.0 * x1 * x2)
        for x1, x2, w in low_nodes
    ]

    rep = analyze_2d_gauss_legendre_uq(
        samples,
        qoi_name="analytic_poly",
        quadrature_order=5,
        safety_ceiling=20.0,
        disc_error_bound=0.1,
        nominal_qoi=10.0,
        low_order_samples=low_samples,
    )
    assert rep.mean == pytest.approx(10.0, abs=1e-12)
    assert rep.std == pytest.approx(math.sqrt(34.0 / 9.0), abs=1e-12)
    assert rep.sobol_s1 == pytest.approx((3.0) / (34.0 / 9.0), abs=1e-12)
    assert rep.sobol_s2 == pytest.approx((1.0 / 3.0) / (34.0 / 9.0), abs=1e-12)
    assert rep.sobol_s12 == pytest.approx((4.0 / 9.0) / (34.0 / 9.0), abs=1e-12)
    assert rep.sobol_s1 + rep.sobol_s2 + rep.sobol_s12 == pytest.approx(1.0, abs=1e-12)
    assert rep.collocation_mean_diff_vs_low == pytest.approx(0.0, abs=1e-12)
    assert rep.verdict == "CERTIFIED_ROBUST"

    # Tight safety_ceiling where nominal (10.0) passes but worst-case (16.1) triggers ESCALATE_HITL
    rep_escalate = analyze_2d_gauss_legendre_uq(
        samples,
        qoi_name="analytic_poly",
        quadrature_order=5,
        safety_ceiling=12.0,
        disc_error_bound=0.1,
        nominal_qoi=10.0,
    )
    assert rep_escalate.nominal_passes_ceiling is True
    assert rep_escalate.verdict == "ESCALATE_HITL"
