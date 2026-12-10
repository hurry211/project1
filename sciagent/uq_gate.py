"""Level-5 Validation Gate: Certified gPC/Sobol UQ, Tail Risk (CVaR/Cantelli), Multi-Fidelity & Smolyak Sparse Grids."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class UQSample:
    """Single 2D stochastic collocation evaluation."""

    xi1: float
    xi2: float
    prob_weight: float
    qoi: float


@dataclass(frozen=True)
class UQReport:
    """Complete Level-5 UQ report with Total Error Budget, CVaR/Cantelli tail risk, and Sobol decomposition."""

    qoi_name: str
    quadrature_order: int
    n_samples: int
    pce_max_degree: int
    nominal_qoi: float
    mean: float
    std: float
    cov: float
    min_collocation: float
    max_collocation: float
    q99_surrogate: float
    max_surrogate: float
    disc_error_bound: float
    certified_upper_bound: float
    safety_ceiling: float
    sobol_s1: float
    sobol_s2: float
    sobol_s12: float
    sobol_st1: float
    sobol_st2: float
    collocation_mean_diff_vs_low: float | None
    nominal_passes_ceiling: bool
    verdict: str  # CERTIFIED_ROBUST | ESCALATE_HITL
    # Upgraded Level-5+ error-budget & tail-risk fields (with defaults for backward compatibility):
    distribution: str = "uniform"
    grid_lipschitz_pad: float = 0.0
    surrogate_trunc_bound: float = 0.0
    total_certified_upper_bound: float = 0.0
    var_95: float = 0.0
    var_99: float = 0.0
    cvar_99: float = 0.0
    exceedance_prob_surrogate: float = 0.0
    cantelli_exceedance_upper: float = 0.0
    risk_tier: str = "CERTIFIED_ROBUST"  # CERTIFIED_ROBUST | TAIL_ONLY_EXCEEDANCE | HIGH_PROB_EXCEEDANCE
    anisotropic_recommended_orders: tuple[int, int] = (5, 5)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MultiFidelityUQReport:
    """Multi-fidelity control-variate gPC report combining high-order coarse + low-order discrepancy solves."""

    qoi_name: str
    coarse_order: int
    delta_order: int
    n_coarse_samples: int
    n_fine_samples: int
    equivalent_single_fidelity_samples: int
    fine_sample_saving_ratio: float
    correlation_coarse_fine: float
    variance_reduction_ratio: float
    mean: float
    std: float
    cvar_99: float
    max_surrogate: float
    total_certified_upper_bound: float
    sobol_s1: float
    sobol_s2: float
    sobol_s12: float
    safety_ceiling: float
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SparseGridNode:
    """Single d-dimensional Smolyak sparse-grid collocation point and weight (summing to 1.0)."""

    coords: tuple[float, ...]
    weight: float


@dataclass(frozen=True)
class SparseGridUQReport:
    """d-dimensional Smolyak sparse-grid gPC & Sobol report."""

    qoi_name: str
    dimension: int
    level: int
    pce_total_degree: int
    n_sparse_samples: int
    tensor_equivalent_samples: int
    sample_reduction_factor: float
    mean: float
    std: float
    sobol_first: tuple[float, ...]
    sobol_total: tuple[float, ...]
    recommended_active_dims: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _legendre_1d_table(xs: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate orthonormal Legendre polynomials sqrt(2k+1)*P_k(x) for k=0..degree on array xs."""
    n = len(xs)
    table = np.zeros((degree + 1, n), dtype=np.float64)
    p_prev = np.zeros(n, dtype=np.float64)
    p_curr = np.ones(n, dtype=np.float64)
    table[0] = p_curr
    if degree == 0:
        return table
    p_next = xs.copy()
    table[1] = math.sqrt(3.0) * p_next
    p_prev, p_curr = p_curr, p_next
    for k in range(1, degree):
        p_next = ((2 * k + 1) * xs * p_curr - k * p_prev) / (k + 1)
        table[k + 1] = math.sqrt(2 * (k + 1) + 1) * p_next
        p_prev, p_curr = p_curr, p_next
    return table


def _legendre_1d_deriv_table(xs: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate first derivatives of orthonormal Legendre polynomials sqrt(2k+1)*P_k'(x)."""
    n = len(xs)
    p_raw = np.zeros((degree + 1, n), dtype=np.float64)
    dp_raw = np.zeros((degree + 1, n), dtype=np.float64)
    p_raw[0] = 1.0
    if degree >= 1:
        p_raw[1] = xs
        dp_raw[1] = 1.0
    for k in range(1, degree):
        p_raw[k + 1] = ((2 * k + 1) * xs * p_raw[k] - k * p_raw[k - 1]) / (k + 1)
        dp_raw[k + 1] = (k + 1) * p_raw[k] + xs * dp_raw[k]
    scales = np.sqrt(2.0 * np.arange(degree + 1) + 1.0)[:, None]
    return scales * dp_raw


def _jacobi_1d_quadrature(order: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Golub-Welsch symmetric Gauss-Jacobi quadrature on [-1, 1] with probability weights summing to 1.

    Weight proportional to (1 - x^2)^alpha on [-1, 1] (alpha=0 is Uniform; alpha>0 is symmetric Beta(alpha+1, alpha+1)).
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    if alpha <= -1.0:
        raise ValueError("alpha must be > -1")
    if order == 1:
        return np.array([0.0]), np.array([1.0])
    k = np.arange(1, order, dtype=np.float64)
    # Symmetric Jacobi (alpha == beta): diagonal is 0; off-diagonal beta_k:
    num = 4.0 * k * (k + alpha) * (k + alpha) * (k + 2.0 * alpha)
    den = ((2.0 * k + 2.0 * alpha) ** 2) * (2.0 * k + 2.0 * alpha + 1.0) * (2.0 * k + 2.0 * alpha - 1.0)
    off = np.sqrt(num / den)
    j_mat = np.diag(off, 1) + np.diag(off, -1)
    pts, vecs = np.linalg.eigh(j_mat)
    wts = vecs[0, :] ** 2
    wts = wts / np.sum(wts)
    return pts, wts


def _jacobi_1d_orthonormal_table(xs: np.ndarray, degree: int, alpha: float) -> np.ndarray:
    """Orthonormal symmetric Gegenbauer/Jacobi polynomials on [-1, 1] wrt normalized Beta(alpha+1, alpha+1) density."""
    if abs(alpha) < 1e-14:
        return _legendre_1d_table(xs, degree)
    n = len(xs)
    table = np.zeros((degree + 1, n), dtype=np.float64)
    table[0] = 1.0
    if degree == 0:
        return table
    # Recurrence via three-term Gram-Schmidt coefficients matching Golub-Welsch off-diagonals
    k_arr = np.arange(1, degree + 1, dtype=np.float64)
    num = 4.0 * k_arr * (k_arr + alpha) * (k_arr + alpha) * (k_arr + 2.0 * alpha)
    den = ((2.0 * k_arr + 2.0 * alpha) ** 2) * (2.0 * k_arr + 2.0 * alpha + 1.0) * (2.0 * k_arr + 2.0 * alpha - 1.0)
    b = np.sqrt(num / den)
    table[1] = xs / b[0]
    for k in range(1, degree):
        table[k + 1] = (xs * table[k] - b[k - 1] * table[k - 1]) / b[k]
    return table


def gauss_legendre_tensor_2d(order: int) -> list[tuple[float, float, float]]:
    """Return tensor-product 2D Gauss-Legendre points (xi1, xi2, prob_weight) summing to 1.0."""
    pts, wts = np.polynomial.legendre.leggauss(order)
    pw = wts * 0.5
    nodes: list[tuple[float, float, float]] = []
    for x1, w1 in zip(pts, pw):
        for x2, w2 in zip(pts, pw):
            nodes.append((float(x1), float(x2), float(w1 * w2)))
    return nodes


def gauss_jacobi_tensor_2d(order: int, alpha: float = 2.0) -> list[tuple[float, float, float]]:
    """Return tensor-product 2D symmetric Gauss-Jacobi points for Beta(alpha+1, alpha+1) inputs on [-1, 1]^2."""
    pts, pw = _jacobi_1d_quadrature(order, alpha)
    nodes: list[tuple[float, float, float]] = []
    for x1, w1 in zip(pts, pw):
        for x2, w2 in zip(pts, pw):
            nodes.append((float(x1), float(x2), float(w1 * w2)))
    return nodes


def recommend_anisotropic_orders(
    sobol_totals: Sequence[float],
    *,
    min_order: int = 2,
    max_order: int = 7,
    inactive_threshold: float = 0.05,
) -> tuple[int, ...]:
    """Allocate per-parameter collocation orders proportional to total Sobol sensitivity S_{T,i}."""
    st = [max(0.0, float(v)) for v in sobol_totals]
    max_s = max(st, default=0.0)
    if max_s <= 1e-15:
        return tuple(min_order for _ in st)
    orders: list[int] = []
    for s in st:
        if s < inactive_threshold:
            orders.append(min_order)
        else:
            ratio = math.sqrt(s / max_s)
            ord_i = int(round(min_order + ratio * (max_order - min_order)))
            orders.append(max(min_order, min(max_order, ord_i)))
    return tuple(orders)


def _weighted_quantile_and_cvar(values: np.ndarray, weights: np.ndarray, q: float) -> tuple[float, float]:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(0, idx), len(v_sorted) - 1)
    var_q = float(v_sorted[idx])
    tail_mask = v_sorted >= var_q
    tail_w = float(np.sum(w_sorted[tail_mask]))
    cvar_q = float(np.sum(v_sorted[tail_mask] * w_sorted[tail_mask]) / tail_w) if tail_w > 0 else var_q
    return var_q, cvar_q


def analyze_2d_gauss_legendre_uq(
    samples: Sequence[UQSample],
    *,
    qoi_name: str,
    quadrature_order: int,
    safety_ceiling: float,
    disc_error_bound: float = 0.0,
    nominal_qoi: float | None = None,
    low_order_samples: Sequence[UQSample] | None = None,
    dense_grid: int = 101,
    jacobi_alpha: float = 0.0,
) -> UQReport:
    """Project 2D tensor Gauss-Legendre/Jacobi collocation samples onto orthonormal gPC with full error & risk bounds."""
    expected_n = quadrature_order * quadrature_order
    if len(samples) != expected_n:
        raise ValueError(f"Expected {expected_n} tensor-product samples, got {len(samples)}")
    if safety_ceiling <= 0 or disc_error_bound < 0:
        raise ValueError("safety_ceiling must be > 0 and disc_error_bound >= 0")

    pce_degree = quadrature_order - 1
    xi1 = np.array([s.xi1 for s in samples], dtype=np.float64)
    xi2 = np.array([s.xi2 for s in samples], dtype=np.float64)
    pw = np.array([s.prob_weight for s in samples], dtype=np.float64)
    qvals = np.array([s.qoi for s in samples], dtype=np.float64)

    weight_sum = float(np.sum(pw))
    if not math.isclose(weight_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Probability weights must sum to 1.0, got {weight_sum}")

    psi1 = _jacobi_1d_orthonormal_table(xi1, pce_degree, jacobi_alpha)
    psi2 = _jacobi_1d_orthonormal_table(xi2, pce_degree, jacobi_alpha)

    coeffs = np.zeros((pce_degree + 1, pce_degree + 1), dtype=np.float64)
    for k1 in range(pce_degree + 1):
        for k2 in range(pce_degree + 1):
            coeffs[k1, k2] = float(np.sum(pw * qvals * psi1[k1] * psi2[k2]))

    mean = float(coeffs[0, 0])
    var_1 = float(np.sum(coeffs[1:, 0] ** 2))
    var_2 = float(np.sum(coeffs[0, 1:] ** 2))
    var_12 = float(np.sum(coeffs[1:, 1:] ** 2))
    total_var = var_1 + var_2 + var_12
    std = math.sqrt(max(0.0, total_var))
    cov = std / abs(mean) if mean != 0.0 else 0.0

    if total_var > 1e-30:
        s1 = var_1 / total_var
        s2 = var_2 / total_var
        s12 = var_12 / total_var
    else:
        s1 = s2 = s12 = 0.0

    # 1) Dense [-1, 1]^2 search for worst-case extremum + Lipschitz inter-grid padding
    axis = np.linspace(-1.0, 1.0, dense_grid)
    g1, g2 = np.meshgrid(axis, axis, indexing="ij")
    flat1, flat2 = g1.ravel(), g2.ravel()
    d_psi1 = _jacobi_1d_orthonormal_table(flat1, pce_degree, jacobi_alpha)
    d_psi2 = _jacobi_1d_orthonormal_table(flat2, pce_degree, jacobi_alpha)
    dense_vals = np.einsum("ij,in,jn->n", coeffs, d_psi1, d_psi2, optimize=True)
    max_surrogate = float(np.max(dense_vals))

    # Gradient Lipschitz pad between grid points (half-cell diagonal = sqrt(2) / (dense_grid - 1))
    if abs(jacobi_alpha) < 1e-14 and dense_grid > 1 and pce_degree >= 1:
        dp1 = _legendre_1d_deriv_table(flat1, pce_degree)
        dp2 = _legendre_1d_deriv_table(flat2, pce_degree)
        grad1 = np.einsum("ij,in,jn->n", coeffs, dp1, d_psi2, optimize=True)
        grad2 = np.einsum("ij,in,jn->n", coeffs, d_psi1, dp2, optimize=True)
        max_grad_norm = float(np.max(np.sqrt(grad1 ** 2 + grad2 ** 2)))
        half_diag = math.sqrt(2.0) / (dense_grid - 1)
        grid_lip_pad = 0.5 * half_diag * max_grad_norm
    else:
        grid_lip_pad = 0.0

    # Spectral truncation bound from top-degree modal shell max(k1, k2) == pce_degree
    trunc_bound = 0.0
    if pce_degree >= 2:
        for k1 in range(pce_degree + 1):
            for k2 in range(pce_degree + 1):
                if max(k1, k2) == pce_degree:
                    sup_basis = math.sqrt((2 * k1 + 1) * (2 * k2 + 1)) if abs(jacobi_alpha) < 1e-14 else (
                        float(np.max(np.abs(d_psi1[k1]))) * float(np.max(np.abs(d_psi2[k2])))
                    )
                    trunc_bound += abs(float(coeffs[k1, k2])) * sup_basis

    # 2) High-order probability-weighted quadrature grid for VaR, CVaR, and exceedance probability
    q_pts, q_wts = _jacobi_1d_quadrature(max(64, dense_grid), jacobi_alpha)
    qg1, qg2 = np.meshgrid(q_pts, q_pts, indexing="ij")
    qw1, qw2 = np.meshgrid(q_wts, q_wts, indexing="ij")
    q_flat1, q_flat2 = qg1.ravel(), qg2.ravel()
    q_weights = (qw1 * qw2).ravel()
    qp1 = _jacobi_1d_orthonormal_table(q_flat1, pce_degree, jacobi_alpha)
    qp2 = _jacobi_1d_orthonormal_table(q_flat2, pce_degree, jacobi_alpha)
    prob_vals = np.einsum("ij,in,jn->n", coeffs, qp1, qp2, optimize=True)

    var_95, _ = _weighted_quantile_and_cvar(prob_vals, q_weights, 0.95)
    var_99, cvar_99 = _weighted_quantile_and_cvar(prob_vals, q_weights, 0.99)
    q99_surrogate = float(np.quantile(dense_vals, 0.99)) if abs(jacobi_alpha) < 1e-14 else var_99

    certified_upper = max_surrogate + disc_error_bound
    total_certified_upper = max_surrogate + grid_lip_pad + trunc_bound + disc_error_bound

    exceed_mask = (prob_vals + disc_error_bound) > safety_ceiling
    exceed_prob = float(np.sum(q_weights[exceed_mask]))

    margin = safety_ceiling - disc_error_bound - trunc_bound - mean
    if margin <= 0.0:
        cantelli_upper = 1.0
    elif total_var <= 1e-30:
        cantelli_upper = 0.0
    else:
        cantelli_upper = float(total_var / (total_var + margin * margin))

    if nominal_qoi is None:
        n0_1 = _jacobi_1d_orthonormal_table(np.array([0.0]), pce_degree, jacobi_alpha)[:, 0]
        n0_2 = _jacobi_1d_orthonormal_table(np.array([0.0]), pce_degree, jacobi_alpha)[:, 0]
        nominal_val = float(np.einsum("ij,i,j->", coeffs, n0_1, n0_2))
    else:
        nominal_val = float(nominal_qoi)

    mean_diff = None
    if low_order_samples is not None:
        low_mean = float(sum(s.prob_weight * s.qoi for s in low_order_samples))
        mean_diff = abs(mean - low_mean)

    nominal_ok = (nominal_val + disc_error_bound) <= safety_ceiling
    verdict = "CERTIFIED_ROBUST" if certified_upper <= safety_ceiling else "ESCALATE_HITL"
    if total_certified_upper <= safety_ceiling:
        risk_tier = "CERTIFIED_ROBUST"
    elif (cvar_99 + disc_error_bound) <= safety_ceiling:
        risk_tier = "TAIL_ONLY_EXCEEDANCE"
    else:
        risk_tier = "HIGH_PROB_EXCEEDANCE"

    st1 = s1 + s12
    st2 = s2 + s12
    aniso = recommend_anisotropic_orders((st1, st2), min_order=2, max_order=max(5, quadrature_order))
    dist_name = "uniform" if abs(jacobi_alpha) < 1e-14 else f"symmetric_beta({jacobi_alpha + 1:.1f},{jacobi_alpha + 1:.1f})"

    return UQReport(
        qoi_name=qoi_name,
        quadrature_order=quadrature_order,
        n_samples=len(samples),
        pce_max_degree=pce_degree,
        nominal_qoi=nominal_val,
        mean=mean,
        std=std,
        cov=cov,
        min_collocation=float(np.min(qvals)),
        max_collocation=float(np.max(qvals)),
        q99_surrogate=q99_surrogate,
        max_surrogate=max_surrogate,
        disc_error_bound=disc_error_bound,
        certified_upper_bound=certified_upper,
        safety_ceiling=safety_ceiling,
        sobol_s1=s1,
        sobol_s2=s2,
        sobol_s12=s12,
        sobol_st1=st1,
        sobol_st2=st2,
        collocation_mean_diff_vs_low=mean_diff,
        nominal_passes_ceiling=nominal_ok,
        verdict=verdict,
        distribution=dist_name,
        grid_lipschitz_pad=grid_lip_pad,
        surrogate_trunc_bound=trunc_bound,
        total_certified_upper_bound=total_certified_upper,
        var_95=var_95,
        var_99=var_99,
        cvar_99=cvar_99,
        exceedance_prob_surrogate=exceed_prob,
        cantelli_exceedance_upper=cantelli_upper,
        risk_tier=risk_tier,
        anisotropic_recommended_orders=(aniso[0], aniso[1]),
    )


def analyze_multifidelity_2d_uq(
    coarse_high_samples: Sequence[UQSample],
    coarse_low_samples: Sequence[UQSample],
    fine_low_samples: Sequence[UQSample],
    *,
    qoi_name: str,
    coarse_order: int,
    delta_order: int,
    safety_ceiling: float,
    fine_disc_error_bound: float = 0.0,
    dense_grid: int = 101,
) -> MultiFidelityUQReport:
    """Multi-fidelity gPC expansion Q_MF(xi) = Q_{coarse, P_hi}(xi) + (Q_fine - Q_coarse)_{P_lo}(xi)."""
    if delta_order > coarse_order:
        raise ValueError("delta_order must be <= coarse_order")
    if len(coarse_high_samples) != coarse_order ** 2:
        raise ValueError("coarse_high_samples count mismatch")
    if len(coarse_low_samples) != delta_order ** 2 or len(fine_low_samples) != delta_order ** 2:
        raise ValueError("low-order paired sample count mismatch")

    p_hi = coarse_order - 1
    p_lo = delta_order - 1

    def project(samps: Sequence[UQSample], deg: int) -> np.ndarray:
        x1 = np.array([s.xi1 for s in samps], dtype=np.float64)
        x2 = np.array([s.xi2 for s in samps], dtype=np.float64)
        w = np.array([s.prob_weight for s in samps], dtype=np.float64)
        q = np.array([s.qoi for s in samps], dtype=np.float64)
        t1 = _legendre_1d_table(x1, deg)
        t2 = _legendre_1d_table(x2, deg)
        return np.einsum("n,n,in,jn->ij", w, q, t1, t2, optimize=True)

    c_hi = project(coarse_high_samples, p_hi)
    delta_samps = []
    qc_vec = []
    qf_vec = []
    w_low = []
    for sc, sf in zip(coarse_low_samples, fine_low_samples):
        if abs(sc.xi1 - sf.xi1) > 1e-12 or abs(sc.xi2 - sf.xi2) > 1e-12:
            raise ValueError("coarse_low_samples and fine_low_samples nodes must align")
        delta_samps.append(UQSample(sf.xi1, sf.xi2, sf.prob_weight, sf.qoi - sc.qoi))
        qc_vec.append(sc.qoi)
        qf_vec.append(sf.qoi)
        w_low.append(sf.prob_weight)

    c_delta = project(delta_samps, p_lo)
    c_mf = c_hi.copy()
    c_mf[: p_lo + 1, : p_lo + 1] += c_delta

    qc_arr = np.asarray(qc_vec, dtype=np.float64)
    qf_arr = np.asarray(qf_vec, dtype=np.float64)
    w_arr = np.asarray(w_low, dtype=np.float64)
    mc = float(np.sum(w_arr * qc_arr))
    mf = float(np.sum(w_arr * qf_arr))
    vc = float(np.sum(w_arr * (qc_arr - mc) ** 2))
    vf = float(np.sum(w_arr * (qf_arr - mf) ** 2))
    cov_cf = float(np.sum(w_arr * (qc_arr - mc) * (qf_arr - mf)))
    corr = cov_cf / math.sqrt(max(1e-30, vc * vf)) if vc > 0 and vf > 0 else 1.0
    v_delta = float(np.sum(c_delta[1:, :] ** 2) + np.sum(c_delta[0, 1:] ** 2))
    var_red = v_delta / max(1e-30, vf) if vf > 0 else 0.0

    mean = float(c_mf[0, 0])
    var_1 = float(np.sum(c_mf[1:, 0] ** 2))
    var_2 = float(np.sum(c_mf[0, 1:] ** 2))
    var_12 = float(np.sum(c_mf[1:, 1:] ** 2))
    tot_var = var_1 + var_2 + var_12
    std = math.sqrt(max(0.0, tot_var))
    s1 = var_1 / tot_var if tot_var > 1e-30 else 0.0
    s2 = var_2 / tot_var if tot_var > 1e-30 else 0.0
    s12 = var_12 / tot_var if tot_var > 1e-30 else 0.0

    q_pts, q_wts = _jacobi_1d_quadrature(max(64, dense_grid), 0.0)
    qg1, qg2 = np.meshgrid(q_pts, q_pts, indexing="ij")
    qw = (np.meshgrid(q_wts, q_wts, indexing="ij")[0] * np.meshgrid(q_wts, q_wts, indexing="ij")[1]).ravel()
    qp1 = _legendre_1d_table(qg1.ravel(), p_hi)
    qp2 = _legendre_1d_table(qg2.ravel(), p_hi)
    prob_vals = np.einsum("ij,in,jn->n", c_mf, qp1, qp2, optimize=True)
    _, cvar_99 = _weighted_quantile_and_cvar(prob_vals, qw, 0.99)

    axis = np.linspace(-1.0, 1.0, dense_grid)
    g1, g2 = np.meshgrid(axis, axis, indexing="ij")
    dp1 = _legendre_1d_table(g1.ravel(), p_hi)
    dp2 = _legendre_1d_table(g2.ravel(), p_hi)
    dense_vals = np.einsum("ij,in,jn->n", c_mf, dp1, dp2, optimize=True)
    max_surr = float(np.max(dense_vals))

    deriv1 = _legendre_1d_deriv_table(g1.ravel(), p_hi)
    deriv2 = _legendre_1d_deriv_table(g2.ravel(), p_hi)
    gr1 = np.einsum("ij,in,jn->n", c_mf, deriv1, dp2, optimize=True)
    gr2 = np.einsum("ij,in,jn->n", c_mf, dp1, deriv2, optimize=True)
    lip_pad = 0.5 * (math.sqrt(2.0) / (dense_grid - 1)) * float(np.max(np.sqrt(gr1 ** 2 + gr2 ** 2)))
    trunc = sum(
        abs(float(c_mf[k1, k2])) * math.sqrt((2 * k1 + 1) * (2 * k2 + 1))
        for k1 in range(p_hi + 1)
        for k2 in range(p_hi + 1)
        if max(k1, k2) == p_hi
    )
    tot_upper = max_surr + lip_pad + trunc + fine_disc_error_bound
    verdict = "CERTIFIED_ROBUST" if tot_upper <= safety_ceiling else "ESCALATE_HITL"

    n_fine = len(fine_low_samples)
    equiv = len(coarse_high_samples)
    return MultiFidelityUQReport(
        qoi_name=qoi_name,
        coarse_order=coarse_order,
        delta_order=delta_order,
        n_coarse_samples=len(coarse_high_samples),
        n_fine_samples=n_fine,
        equivalent_single_fidelity_samples=equiv,
        fine_sample_saving_ratio=1.0 - (n_fine / equiv),
        correlation_coarse_fine=corr,
        variance_reduction_ratio=var_red,
        mean=mean,
        std=std,
        cvar_99=cvar_99,
        max_surrogate=max_surr,
        total_certified_upper_bound=tot_upper,
        sobol_s1=s1,
        sobol_s2=s2,
        sobol_s12=s12,
        safety_ceiling=safety_ceiling,
        verdict=verdict,
    )


def _1d_rule_for_level(level_1d: int) -> tuple[np.ndarray, np.ndarray]:
    """1-indexed 1D Gauss-Legendre rule with odd node counts m(1)=1, m(2)=3, m(3)=5, m(i)=2i-1."""
    m = 1 if level_1d == 1 else (2 * level_1d - 1)
    pts, wts = np.polynomial.legendre.leggauss(m)
    return pts, wts * 0.5


def smolyak_sparse_grid(dimension: int, level: int) -> list[SparseGridNode]:
    """Construct d-dimensional isotropic Smolyak sparse-grid Gauss-Legendre rule on [-1, 1]^d.

    Exact for all polynomials of total degree <= 2*level + 1 with far fewer nodes than (2*level+1)^d tensor grids.
    level=0 -> 1 point; level=1 -> 2d+1 points; level=2 in 3D -> 25 pts (vs 5^3=125), in 4D -> 41 pts (vs 5^4=625).
    """
    if dimension < 1 or level < 0:
        raise ValueError("dimension must be >= 1 and level >= 0")

    # Smolyak index sum q = level + dimension; sum of 1-based multi-indices i_1 + ... + i_d in [q - d + 1, q]
    q = level + dimension
    lo_sum = max(dimension, q - dimension + 1)
    rules_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for lvl_1d in range(1, level + 2):
        rules_cache[lvl_1d] = _1d_rule_for_level(lvl_1d)

    accum: dict[tuple[int, ...], tuple[tuple[float, ...], float]] = {}

    def enum_multi_indices(dim_left: int, min_rem: int, max_rem: int, prefix: tuple[int, ...]):
        if dim_left == 1:
            for last in range(max(1, min_rem), max_rem + 1):
                yield prefix + (last,)
            return
        for cur in range(1, max_rem - (dim_left - 1) + 1):
            yield from enum_multi_indices(dim_left - 1, min_rem - cur, max_rem - cur, prefix + (cur,))

    for multi_i in enum_multi_indices(dimension, lo_sum, q, ()):
        s = sum(multi_i)
        diff = q - s
        comb_coeff = ((-1) ** diff) * math.comb(dimension - 1, diff)
        if comb_coeff == 0:
            continue
        pts_lists = [rules_cache[i][0] for i in multi_i]
        wts_lists = [rules_cache[i][1] for i in multi_i]
        for pt_idx_tuple in product(*(range(len(p)) for p in pts_lists)):
            coords = tuple(0.0 if abs(float(pts_lists[d][idx])) < 1e-15 else float(pts_lists[d][idx])
                           for d, idx in enumerate(pt_idx_tuple))
            w_prod = 1.0
            for d, idx in enumerate(pt_idx_tuple):
                w_prod *= float(wts_lists[d][idx])
            key = tuple(int(round(c * 1e12)) for c in coords)
            if key in accum:
                prev_c, prev_w = accum[key]
                accum[key] = (prev_c, prev_w + comb_coeff * w_prod)
            else:
                accum[key] = (coords, comb_coeff * w_prod)

    nodes = [
        SparseGridNode(coords=c, weight=w)
        for c, w in sorted(accum.values(), key=lambda item: item[0])
        if abs(w) > 1e-15
    ]
    return nodes


def analyze_nd_sparse_gpc_uq(
    nodes: Sequence[SparseGridNode],
    qoi_values: Sequence[float],
    *,
    qoi_name: str,
    dimension: int,
    level: int,
) -> SparseGridUQReport:
    """Project d-dimensional Smolyak sparse-grid evaluations onto total-degree <= level orthonormal Legendre gPC."""
    if len(nodes) != len(qoi_values):
        raise ValueError("nodes and qoi_values must have equal length")
    p_deg = max(1, level)
    coords = np.array([n.coords for n in nodes], dtype=np.float64)
    weights = np.array([n.weight for n in nodes], dtype=np.float64)
    qvals = np.array(qoi_values, dtype=np.float64)

    # Enumerate multi-indices k in N_0^d with sum(k) <= p_deg
    multi_k: list[tuple[int, ...]] = []

    def gen_k(dim_left: int, rem: int, prefix: tuple[int, ...]):
        if dim_left == 1:
            for k in range(rem + 1):
                multi_k.append(prefix + (k,))
            return
        for k in range(rem + 1):
            gen_k(dim_left - 1, rem - k, prefix + (k,))

    gen_k(dimension, p_deg, ())

    # Evaluate 1D tables per dimension: shape (dimension, p_deg + 1, n_samples)
    tables_1d = [_legendre_1d_table(coords[:, d], p_deg) for d in range(dimension)]

    coeffs: dict[tuple[int, ...], float] = {}
    for k_tup in multi_k:
        basis_vals = np.ones(len(nodes), dtype=np.float64)
        for d, kd in enumerate(k_tup):
            if kd > 0:
                basis_vals = basis_vals * tables_1d[d][kd]
        # Exact quadrature projection (exact because Smolyak level L integrates degree <= 2L+1, and 2*p_deg = 2L < 2L+1!)
        coeffs[k_tup] = float(np.sum(weights * qvals * basis_vals))

    zero_k = (0,) * dimension
    mean = coeffs[zero_k]
    total_var = sum(c * c for k, c in coeffs.items() if k != zero_k)
    std = math.sqrt(max(0.0, total_var))

    sobol_first: list[float] = []
    sobol_total: list[float] = []
    for d in range(dimension):
        if total_var <= 1e-30:
            sobol_first.append(0.0)
            sobol_total.append(0.0)
            continue
        # First-order S_d: k_d > 0 and k_j == 0 for all j != d
        v_first = sum(
            c * c for k, c in coeffs.items()
            if k[d] > 0 and all(k[j] == 0 for j in range(dimension) if j != d)
        )
        # Total-order S_{T,d}: any multi-index with k_d > 0
        v_tot = sum(c * c for k, c in coeffs.items() if k[d] > 0)
        sobol_first.append(v_first / total_var)
        sobol_total.append(v_tot / total_var)

    tensor_1d_m = 2 * level + 1 if level >= 1 else 1
    tensor_equiv = tensor_1d_m ** dimension
    active = tuple(d for d, st in enumerate(sobol_total) if st >= 0.05)

    return SparseGridUQReport(
        qoi_name=qoi_name,
        dimension=dimension,
        level=level,
        pce_total_degree=p_deg,
        n_sparse_samples=len(nodes),
        tensor_equivalent_samples=tensor_equiv,
        sample_reduction_factor=tensor_equiv / max(1, len(nodes)),
        mean=mean,
        std=std,
        sobol_first=tuple(sobol_first),
        sobol_total=tuple(sobol_total),
        recommended_active_dims=active,
    )
