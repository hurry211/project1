"""Level-5 Validation Gate: 2D Gauss-Legendre Stochastic Collocation & Legendre gPC / Sobol UQ."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class UQSample:
    """Single stochastic collocation evaluation."""

    xi1: float
    xi2: float
    prob_weight: float
    qoi: float


@dataclass(frozen=True)
class UQReport:
    """Complete Level-5 UQ report with Polynomial Chaos Sobol decomposition and ceiling verdict."""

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
        # (k+1) P_{k+1} = (2k+1) x P_k - k P_{k-1}
        p_next = ((2 * k + 1) * xs * p_curr - k * p_prev) / (k + 1)
        table[k + 1] = math.sqrt(2 * (k + 1) + 1) * p_next
        p_prev, p_curr = p_curr, p_next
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
) -> UQReport:
    """Project 2D tensor Gauss-Legendre collocation samples onto orthonormal Legendre gPC."""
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

    psi1 = _legendre_1d_table(xi1, pce_degree)
    psi2 = _legendre_1d_table(xi2, pce_degree)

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

    # Evaluate dense surrogate on [-1, 1]^2 for worst-case & 99th-percentile tail estimation.
    axis = np.linspace(-1.0, 1.0, dense_grid)
    g1, g2 = np.meshgrid(axis, axis, indexing="ij")
    flat1, flat2 = g1.ravel(), g2.ravel()
    d_psi1 = _legendre_1d_table(flat1, pce_degree)
    d_psi2 = _legendre_1d_table(flat2, pce_degree)
    dense_vals = np.zeros_like(flat1)
    for k1 in range(pce_degree + 1):
        for k2 in range(pce_degree + 1):
            if abs(coeffs[k1, k2]) > 0.0:
                dense_vals += coeffs[k1, k2] * d_psi1[k1] * d_psi2[k2]

    q99_surrogate = float(np.quantile(dense_vals, 0.99))
    max_surrogate = float(np.max(dense_vals))
    certified_upper = max_surrogate + disc_error_bound

    if nominal_qoi is None:
        # Evaluate gPC at (0, 0) if nominal was not supplied explicitly.
        n0_1 = _legendre_1d_table(np.array([0.0]), pce_degree)[:, 0]
        n0_2 = _legendre_1d_table(np.array([0.0]), pce_degree)[:, 0]
        nominal_val = float(sum(coeffs[k1, k2] * n0_1[k1] * n0_2[k2]
                                for k1 in range(pce_degree + 1)
                                for k2 in range(pce_degree + 1)))
    else:
        nominal_val = float(nominal_qoi)

    mean_diff = None
    if low_order_samples is not None:
        low_mean = float(sum(s.prob_weight * s.qoi for s in low_order_samples))
        mean_diff = abs(mean - low_mean)

    nominal_ok = (nominal_val + disc_error_bound) <= safety_ceiling
    verdict = "CERTIFIED_ROBUST" if certified_upper <= safety_ceiling else "ESCALATE_HITL"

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
        sobol_st1=s1 + s12,
        sobol_st2=s2 + s12,
        collocation_mean_diff_vs_low=mean_diff,
        nominal_passes_ceiling=nominal_ok,
        verdict=verdict,
    )
