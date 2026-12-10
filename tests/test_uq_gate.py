"""Unit tests for Level-5+ gPC/Sobol UQ, Total Error Budget, CVaR/Cantelli, Multi-Fidelity & Smolyak Sparse Grids."""

import json
import math
from pathlib import Path

import pytest

from sciagent.uq_gate import (
    UQSample,
    analyze_2d_gauss_legendre_uq,
    analyze_multifidelity_2d_uq,
    analyze_nd_sparse_gpc_uq,
    gauss_jacobi_tensor_2d,
    gauss_legendre_tensor_2d,
    smolyak_sparse_grid,
)


def test_ishigami_like_polynomial_exact_mean_variance_and_sobol() -> None:
    # q(xi1, xi2) = 10 + 3*xi1 + 1*xi2 + 2*xi1*xi2 for xi1, xi2 ~ Uniform(-1, 1)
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
    # Degree-2 polynomial has zero top-shell (degree-4) truncation remainder
    assert rep.surrogate_trunc_bound == pytest.approx(0.0, abs=1e-12)
    # Continuous max on [-1,1]^2 of 10 + 3*x1 + x2 + 2*x1*x2 is at (1, 1) -> 16.0
    assert rep.total_certified_upper_bound >= 16.1 - 1e-12
    assert rep.cvar_99 >= rep.var_99 >= rep.var_95 > rep.mean
    assert rep.verdict == "CERTIFIED_ROBUST"
    assert rep.risk_tier == "CERTIFIED_ROBUST"

    # Tight safety_ceiling where nominal (10.0) passes but tail exceeds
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
    assert 0.0 < rep_escalate.exceedance_prob_surrogate <= rep_escalate.cantelli_exceedance_upper <= 1.0


def test_symmetric_beta_jacobi_gpc_reduces_tail_variance_vs_uniform() -> None:
    fn = lambda x1, x2: 1.0 + 0.5 * x1 + 0.25 * (x2 ** 2)
    unif_s = [UQSample(x1, x2, w, fn(x1, x2)) for x1, x2, w in gauss_legendre_tensor_2d(5)]
    beta_s = [UQSample(x1, x2, w, fn(x1, x2)) for x1, x2, w in gauss_jacobi_tensor_2d(5, alpha=2.0)]

    r_unif = analyze_2d_gauss_legendre_uq(unif_s, qoi_name="q", quadrature_order=5, safety_ceiling=2.0, jacobi_alpha=0.0)
    r_beta = analyze_2d_gauss_legendre_uq(beta_s, qoi_name="q", quadrature_order=5, safety_ceiling=2.0, jacobi_alpha=2.0)

    # For Beta(3,3) on [-1,1], E[X^2] = 1/7, so E[1 + 0.5*X1 + 0.25*X2^2] = 1 + 0.25/7
    assert r_beta.mean == pytest.approx(1.0 + 0.25 / 7.0, abs=1e-11)
    assert r_beta.std < r_unif.std
    assert r_beta.cvar_99 < r_unif.cvar_99


def test_multifidelity_gpc_recovers_fine_statistics_with_fewer_fine_solves() -> None:
    # True fine response = coarse(x1,x2) + smooth_discrepancy(x1,x2)
    f_coarse = lambda x1, x2: 1.0 / (1.5 + 0.3 * x1 + 0.2 * x2)
    f_fine = lambda x1, x2: f_coarse(x1, x2) + 0.015 * (1.0 + 0.2 * x1 - 0.1 * x2)

    hi_nodes = gauss_legendre_tensor_2d(5)  # 25 solves
    lo_nodes = gauss_legendre_tensor_2d(3)  # 9 solves

    c_hi = [UQSample(x1, x2, w, f_coarse(x1, x2)) for x1, x2, w in hi_nodes]
    c_lo = [UQSample(x1, x2, w, f_coarse(x1, x2)) for x1, x2, w in lo_nodes]
    f_lo = [UQSample(x1, x2, w, f_fine(x1, x2)) for x1, x2, w in lo_nodes]
    f_hi_ref = [UQSample(x1, x2, w, f_fine(x1, x2)) for x1, x2, w in hi_nodes]

    ref = analyze_2d_gauss_legendre_uq(f_hi_ref, qoi_name="fine_ref", quadrature_order=5, safety_ceiling=1.5)
    mf = analyze_multifidelity_2d_uq(
        c_hi, c_lo, f_lo, qoi_name="mf_qoi", coarse_order=5, delta_order=3, safety_ceiling=1.5
    )

    assert mf.n_fine_samples == 9 and mf.equivalent_single_fidelity_samples == 25
    assert mf.fine_sample_saving_ratio == pytest.approx(0.64)
    assert mf.correlation_coarse_fine > 0.999
    assert mf.variance_reduction_ratio < 1e-3
    assert mf.mean == pytest.approx(ref.mean, abs=1e-12)
    assert mf.std == pytest.approx(ref.std, rel=1e-6)
    assert mf.sobol_s1 == pytest.approx(ref.sobol_s1, abs=1e-5)


def test_smolyak_4d_exact_polynomial_moments_and_sample_savings() -> None:
    # 4D polynomial: q(x) = 5 + 2*x0 - 3*x1 + 0.5*x0*x1 + 0.01*x3 (x2 inactive!)
    nodes_4d = smolyak_sparse_grid(dimension=4, level=2)
    assert len(nodes_4d) < 60  # 49 vs 5^4 = 625 (>12x reduction)
    assert sum(n.weight for n in nodes_4d) == pytest.approx(1.0, abs=1e-12)

    vals = [
        5.0 + 2.0 * n.coords[0] - 3.0 * n.coords[1] + 0.5 * n.coords[0] * n.coords[1] + 0.01 * n.coords[3]
        for n in nodes_4d
    ]
    rep = analyze_nd_sparse_gpc_uq(nodes_4d, vals, qoi_name="poly_4d", dimension=4, level=2)

    exact_var = (4.0 / 3.0) + (9.0 / 3.0) + (0.25 / 9.0) + (0.0001 / 3.0)
    assert rep.mean == pytest.approx(5.0, abs=1e-11)
    assert rep.std == pytest.approx(math.sqrt(exact_var), abs=1e-11)
    assert rep.sobol_first[0] == pytest.approx((4.0 / 3.0) / exact_var, abs=1e-11)
    assert rep.sobol_first[1] == pytest.approx((9.0 / 3.0) / exact_var, abs=1e-11)
    assert rep.sobol_total[2] == pytest.approx(0.0, abs=1e-12)
    assert rep.recommended_active_dims == (0, 1)
    assert rep.sample_reduction_factor > 12.0


def test_archived_a100_multi_qoi_sobol_contrast() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    s5_path = repo_root / "evidence" / "frontiers-20261209" / "uq_checkpoint" / "uq_5x5_samples.json"
    rows = json.loads(s5_path.read_text(encoding="utf-8"))
    comp_rep = analyze_2d_gauss_legendre_uq(
        [UQSample(r["xi1"], r["xi2"], r["prob_weight"], r["compliance"]) for r in rows],
        qoi_name="energy_compliance",
        quadrature_order=5,
        safety_ceiling=1.30,
    )
    cent_rep = analyze_2d_gauss_legendre_uq(
        [UQSample(r["xi1"], r["xi2"], r["prob_weight"], r["u_center"]) for r in rows],
        qoi_name="u_center",
        quadrature_order=5,
        safety_ceiling=0.45,
    )
    # Compliance has balanced Sobol indices (~48% vs ~52%), whereas u_center is dominated (>93%) by xi2!
    assert 0.45 <= comp_rep.sobol_s1 <= 0.50 and 0.50 <= comp_rep.sobol_s2 <= 0.55
    assert cent_rep.sobol_s2 > 0.93 and cent_rep.sobol_s1 < 0.07
