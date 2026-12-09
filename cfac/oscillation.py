"""Rigorous non-polynomial cell-oscillation (osc_K) bounds via Interval Jet2 AD.

Closes Open Problem PO3: proves mathematically sound upper bounds on
||f - f_{h,K}||_{L^2(K)}^2 for arbitrary smooth non-polynomial sources f(x, y)
using 2nd-order forward-mode automatic differentiation over outward-rounded
IEEE-754 intervals on cell bounding boxes B_K, Payne-Weinberger convex Poincaré
constants (h_K / pi), and exact triangle centroid-inertia quadrature bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from .batch_checker import (
    BatchCertificate,
    BatchMesh,
    IntervalArray,
    batch_check_rt0,
    batch_check_rt1,
    exact_iv,
    iv_abs,
    iv_add,
    iv_div_pos,
    iv_mul,
    iv_neg,
    iv_scale,
    iv_sq,
    iv_sqrt_nonneg,
    iv_sub,
    iv_sum_pairwise,
    scalar_iv,
)


_NEG_INF = -math.inf
_POS_INF = math.inf
# Strict lower bound on pi: 3.141592653589793 < pi
_PI_LOWER = 3.141592653589793


def _widen2(lo: np.ndarray, hi: np.ndarray) -> IntervalArray:
    """Apply 2-ULP outward widening for transcendental standard-library bounds."""
    return IntervalArray(
        np.nextafter(np.nextafter(lo, _NEG_INF), _NEG_INF),
        np.nextafter(np.nextafter(hi, _POS_INF), _POS_INF),
    )


def iv_exp(a: IntervalArray) -> IntervalArray:
    """Outward-rounded interval exponential on real intervals."""
    return _widen2(np.exp(a.lo), np.exp(a.hi))


def iv_sin(a: IntervalArray) -> IntervalArray:
    """Outward-rounded interval sine handling interior +1/-1 extrema."""
    s_lo = np.sin(a.lo)
    s_hi = np.sin(a.hi)
    min_v = np.minimum(s_lo, s_hi)
    max_v = np.maximum(s_lo, s_hi)

    wide = (a.hi - a.lo) >= 2.0 * math.pi
    # Extrema at pi/2 + 2*k*pi (sin = +1) and -pi/2 + 2*k*pi (sin = -1)
    k_max = np.floor((a.hi - 0.5 * math.pi) / (2.0 * math.pi))
    has_max = wide | ((0.5 * math.pi + 2.0 * math.pi * k_max) >= a.lo)
    k_min = np.floor((a.hi + 0.5 * math.pi) / (2.0 * math.pi))
    has_min = wide | ((-0.5 * math.pi + 2.0 * math.pi * k_min) >= a.lo)

    min_v = np.where(has_min, -1.0, min_v)
    max_v = np.where(has_max, 1.0, max_v)
    res = _widen2(min_v, max_v)
    return IntervalArray(np.maximum(-1.0, res.lo), np.minimum(1.0, res.hi))


def iv_cos(a: IntervalArray) -> IntervalArray:
    """Outward-rounded interval cosine via phase shift cos(x) = sin(x + pi/2)."""
    half_pi = scalar_iv(0.5 * math.pi)
    # 0.5*math.pi is within 1 ULP of exact pi/2
    hp_lo = math.nextafter(0.5 * math.pi, _NEG_INF)
    hp_hi = math.nextafter(0.5 * math.pi, _POS_INF)
    shifted = IntervalArray(
        np.nextafter(a.lo + hp_lo, _NEG_INF),
        np.nextafter(a.hi + hp_hi, _POS_INF),
    )
    return iv_sin(shifted)


@dataclass(frozen=True, slots=True)
class Jet2Interval:
    """Second-order AD jet (val, dx, dy, dxx, dxy, dyy) over IntervalArray."""

    val: IntervalArray
    dx: IntervalArray
    dy: IntervalArray
    dxx: IntervalArray
    dxy: IntervalArray
    dyy: IntervalArray

    @classmethod
    def constant(cls, c: float | IntervalArray, like: IntervalArray) -> "Jet2Interval":
        c_iv = c if isinstance(c, IntervalArray) else scalar_iv(c)
        if c_iv.lo.shape != like.lo.shape:
            b_lo = np.broadcast_to(c_iv.lo, like.lo.shape).copy()
            b_hi = np.broadcast_to(c_iv.hi, like.hi.shape).copy()
            c_iv = IntervalArray(b_lo, b_hi)
        z = IntervalArray(np.zeros_like(like.lo), np.zeros_like(like.hi))
        return cls(c_iv, z, z, z, z, z)

    @classmethod
    def var_x(cls, x: IntervalArray) -> "Jet2Interval":
        z = IntervalArray(np.zeros_like(x.lo), np.zeros_like(x.hi))
        one = IntervalArray(np.ones_like(x.lo), np.ones_like(x.hi))
        return cls(x, one, z, z, z, z)

    @classmethod
    def var_y(cls, y: IntervalArray) -> "Jet2Interval":
        z = IntervalArray(np.zeros_like(y.lo), np.zeros_like(y.hi))
        one = IntervalArray(np.ones_like(y.lo), np.ones_like(y.hi))
        return cls(y, z, one, z, z, z)

    def _coerce(self, other) -> "Jet2Interval":
        if isinstance(other, Jet2Interval):
            return other
        return Jet2Interval.constant(other, self.val)

    def __neg__(self) -> "Jet2Interval":
        return Jet2Interval(
            iv_neg(self.val),
            iv_neg(self.dx),
            iv_neg(self.dy),
            iv_neg(self.dxx),
            iv_neg(self.dxy),
            iv_neg(self.dyy),
        )

    def __add__(self, other) -> "Jet2Interval":
        o = self._coerce(other)
        return Jet2Interval(
            iv_add(self.val, o.val),
            iv_add(self.dx, o.dx),
            iv_add(self.dy, o.dy),
            iv_add(self.dxx, o.dxx),
            iv_add(self.dxy, o.dxy),
            iv_add(self.dyy, o.dyy),
        )

    def __radd__(self, other) -> "Jet2Interval":
        return self.__add__(other)

    def __sub__(self, other) -> "Jet2Interval":
        o = self._coerce(other)
        return Jet2Interval(
            iv_sub(self.val, o.val),
            iv_sub(self.dx, o.dx),
            iv_sub(self.dy, o.dy),
            iv_sub(self.dxx, o.dxx),
            iv_sub(self.dxy, o.dxy),
            iv_sub(self.dyy, o.dyy),
        )

    def __rsub__(self, other) -> "Jet2Interval":
        return self._coerce(other).__sub__(self)

    def __mul__(self, other) -> "Jet2Interval":
        o = self._coerce(other)
        val = iv_mul(self.val, o.val)
        dx = iv_add(iv_mul(self.dx, o.val), iv_mul(self.val, o.dx))
        dy = iv_add(iv_mul(self.dy, o.val), iv_mul(self.val, o.dy))
        dxx = iv_add(
            iv_add(iv_mul(self.dxx, o.val), iv_scale(iv_mul(self.dx, o.dx), 2)),
            iv_mul(self.val, o.dxx),
        )
        dyy = iv_add(
            iv_add(iv_mul(self.dyy, o.val), iv_scale(iv_mul(self.dy, o.dy), 2)),
            iv_mul(self.val, o.dyy),
        )
        dxy = iv_add(
            iv_add(iv_mul(self.dxy, o.val), iv_mul(self.val, o.dxy)),
            iv_add(iv_mul(self.dx, o.dy), iv_mul(self.dy, o.dx)),
        )
        return Jet2Interval(val, dx, dy, dxx, dxy, dyy)

    def __rmul__(self, other) -> "Jet2Interval":
        return self.__mul__(other)


def j_exp(u: Jet2Interval) -> Jet2Interval:
    ev = iv_exp(u.val)
    gx, gy = iv_mul(ev, u.dx), iv_mul(ev, u.dy)
    dxx = iv_mul(ev, iv_add(u.dxx, iv_sq(u.dx)))
    dyy = iv_mul(ev, iv_add(u.dyy, iv_sq(u.dy)))
    dxy = iv_mul(ev, iv_add(u.dxy, iv_mul(u.dx, u.dy)))
    return Jet2Interval(ev, gx, gy, dxx, dxy, dyy)


def j_sin(u: Jet2Interval) -> Jet2Interval:
    sv = iv_sin(u.val)
    cv = iv_cos(u.val)
    gx, gy = iv_mul(cv, u.dx), iv_mul(cv, u.dy)
    dxx = iv_sub(iv_mul(cv, u.dxx), iv_mul(sv, iv_sq(u.dx)))
    dyy = iv_sub(iv_mul(cv, u.dyy), iv_mul(sv, iv_sq(u.dy)))
    dxy = iv_sub(iv_mul(cv, u.dxy), iv_mul(sv, iv_mul(u.dx, u.dy)))
    return Jet2Interval(sv, gx, gy, dxx, dxy, dyy)


def j_cos(u: Jet2Interval) -> Jet2Interval:
    cv = iv_cos(u.val)
    msv = iv_neg(iv_sin(u.val))
    gx, gy = iv_mul(msv, u.dx), iv_mul(msv, u.dy)
    dxx = iv_sub(iv_mul(msv, u.dxx), iv_mul(cv, iv_sq(u.dx)))
    dyy = iv_sub(iv_mul(msv, u.dyy), iv_mul(cv, iv_sq(u.dy)))
    dxy = iv_sub(iv_mul(msv, u.dxy), iv_mul(cv, iv_mul(u.dx, u.dy)))
    return Jet2Interval(cv, gx, gy, dxx, dxy, dyy)


@dataclass(frozen=True, slots=True)
class OscillationEnclosure:
    """Outward-rounded L2^2 oscillation enclosure ||f - f_h||^2 <= total_osc_sq."""

    cell_osc_upper_sq: np.ndarray
    total_osc_sq: float
    total_poincare_sq: float
    total_mean_bias_sq: float
    local_poincare_energy_num_sq: float
    max_hessian_bound: float

    def energy_correction_sq(self, diffusion: float) -> float:
        """Rigorous upper bound on dual oscillation energy squared for given diffusion."""
        k_iv = scalar_iv(diffusion)
        loc_iv = iv_div_pos(scalar_iv(self.local_poincare_energy_num_sq), k_iv)
        bias_iv = iv_div_pos(scalar_iv(self.total_mean_bias_sq), iv_scale(k_iv, 18))
        term_sum = iv_add(iv_sqrt_nonneg(loc_iv), iv_sqrt_nonneg(bias_iv))
        return float(iv_sq(term_sum).hi)


def make_p0_loads(bm: BatchMesh, source_fn: Callable[[Jet2Interval, Jet2Interval], Jet2Interval]) -> np.ndarray:
    """Evaluate centroid f(c_K) P0 load approximation on each mesh cell."""
    one_third = scalar_iv(1.0 / 3.0)
    # Use centroid float midpoint for deterministic frozen P0 coefficient vector
    px = iv_mul(
        one_third,
        iv_add(
            IntervalArray(bm.points.lo[:, 0, 0], bm.points.hi[:, 0, 0]),
            iv_add(
                IntervalArray(bm.points.lo[:, 1, 0], bm.points.hi[:, 1, 0]),
                IntervalArray(bm.points.lo[:, 2, 0], bm.points.hi[:, 2, 0]),
            ),
        ),
    )
    py = iv_mul(
        one_third,
        iv_add(
            IntervalArray(bm.points.lo[:, 0, 1], bm.points.hi[:, 0, 1]),
            iv_add(
                IntervalArray(bm.points.lo[:, 1, 1], bm.points.hi[:, 1, 1]),
                IntervalArray(bm.points.lo[:, 2, 1], bm.points.hi[:, 2, 1]),
            ),
        ),
    )
    jet_c = source_fn(Jet2Interval.var_x(px), Jet2Interval.var_y(py))
    return 0.5 * (jet_c.val.lo + jet_c.val.hi)


def bound_cell_oscillation(
    bm: BatchMesh,
    source_fn: Callable[[Jet2Interval, Jet2Interval], Jet2Interval],
    p0_loads,
) -> OscillationEnclosure:
    """Bound ||f - f_h||_{L^2(K)}^2 rigorously over every cell K using Interval Jet2.

    For convex triangle K:
      ||f - bar_f_K||^2 <= (h_K^2 / pi^2) * |K| * sup_{B_K} (f_x^2 + f_y^2),
      |bar_f_K - f_{h,K}| <= |f(c_K) - f_{h,K}| + 0.5 * ||H_f||_{F, B_K} * (sum_{i<j} ||p_i-p_j||^2 / 36),
      ||f - f_{h,K}||^2 = ||f - bar_f_K||^2 + |K| * (bar_f_K - f_{h,K})^2.
    """
    m = bm.triangles.shape[0]
    area = iv_scale(bm.twice_area, 0.5)
    fh_iv = exact_iv(p0_loads, shape=(m,))

    # Cell bounding box B_K and edge-length^2 sum
    x_min = np.min(bm.points.lo[:, :, 0], axis=1)
    x_max = np.max(bm.points.hi[:, :, 0], axis=1)
    y_min = np.min(bm.points.lo[:, :, 1], axis=1)
    y_max = np.max(bm.points.hi[:, :, 1], axis=1)
    box_x = IntervalArray(x_min, x_max)
    box_y = IntervalArray(y_min, y_max)

    one_third = scalar_iv(1.0 / 3.0)
    cx = iv_mul(
        one_third,
        iv_add(
            IntervalArray(bm.points.lo[:, 0, 0], bm.points.hi[:, 0, 0]),
            iv_add(
                IntervalArray(bm.points.lo[:, 1, 0], bm.points.hi[:, 1, 0]),
                IntervalArray(bm.points.lo[:, 2, 0], bm.points.hi[:, 2, 0]),
            ),
        ),
    )
    cy = iv_mul(
        one_third,
        iv_add(
            IntervalArray(bm.points.lo[:, 0, 1], bm.points.hi[:, 0, 1]),
            iv_add(
                IntervalArray(bm.points.lo[:, 1, 1], bm.points.hi[:, 1, 1]),
                IntervalArray(bm.points.lo[:, 2, 1], bm.points.hi[:, 2, 1]),
            ),
        ),
    )

    # Exact edge squared lengths & h_K^2
    sum_l2 = IntervalArray(np.zeros(m), np.zeros(m))
    h_sq_max = IntervalArray(np.zeros(m), np.zeros(m))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        dx = iv_sub(
            IntervalArray(bm.points.lo[:, i, 0], bm.points.hi[:, i, 0]),
            IntervalArray(bm.points.lo[:, j, 0], bm.points.hi[:, j, 0]),
        )
        dy = iv_sub(
            IntervalArray(bm.points.lo[:, i, 1], bm.points.hi[:, i, 1]),
            IntervalArray(bm.points.lo[:, j, 1], bm.points.hi[:, j, 1]),
        )
        l2 = iv_add(iv_sq(dx), iv_sq(dy))
        sum_l2 = iv_add(sum_l2, l2)
        h_sq_max = IntervalArray(np.maximum(h_sq_max.lo, l2.lo), np.maximum(h_sq_max.hi, l2.hi))

    inertia_k = iv_div_pos(sum_l2, scalar_iv(36.0))
    pi_sq_lo = scalar_iv(math.nextafter(_PI_LOWER * _PI_LOWER, _NEG_INF))

    # Evaluate source Jet2 at centroid and on bounding box B_K
    jet_c = source_fn(Jet2Interval.var_x(cx), Jet2Interval.var_y(cy))
    jet_box = source_fn(Jet2Interval.var_x(box_x), Jet2Interval.var_y(box_y))

    # Sup_{B_K} ||grad f||^2 and ||H_f||_F = sqrt(fxx^2 + 2*fxy^2 + fyy^2)
    grad_sq_box = iv_add(iv_sq(jet_box.dx), iv_sq(jet_box.dy))
    poincare_cell = iv_mul(iv_div_pos(iv_mul(h_sq_max, area), pi_sq_lo), grad_sq_box)

    hess_sq_box = iv_add(iv_sq(jet_box.dxx), iv_add(iv_scale(iv_sq(jet_box.dxy), 2), iv_sq(jet_box.dyy)))
    hess_norm_box = iv_sqrt_nonneg(hess_sq_box)

    centroid_gap = iv_abs(iv_sub(jet_c.val, fh_iv))
    taylor_mean_err = iv_add(centroid_gap, iv_mul(scalar_iv(0.5), iv_mul(hess_norm_box, inertia_k)))
    mean_bias_cell = iv_mul(area, iv_sq(taylor_mean_err))

    cell_osc = iv_add(poincare_cell, mean_bias_cell)
    loc_energy_cell = iv_mul(iv_div_pos(h_sq_max, pi_sq_lo), poincare_cell)
    tot_osc = iv_sum_pairwise(cell_osc)
    tot_poinc = iv_sum_pairwise(poincare_cell)
    tot_bias = iv_sum_pairwise(mean_bias_cell)
    tot_loc_energy = iv_sum_pairwise(loc_energy_cell)
    return OscillationEnclosure(
        cell_osc_upper_sq=cell_osc.hi,
        total_osc_sq=float(tot_osc.hi),
        total_poincare_sq=float(tot_poinc.hi),
        total_mean_bias_sq=float(tot_bias.hi),
        local_poincare_energy_num_sq=float(tot_loc_energy.hi),
        max_hessian_bound=float(np.max(hess_norm_box.hi)),
    )


def certify_nonpolynomial_rt0(
    bm: BatchMesh,
    primal,
    flux,
    p0_loads,
    source_fn: Callable[[Jet2Interval, Jet2Interval], Jet2Interval],
    diffusion: float,
    epsilon: float,
) -> tuple[BatchCertificate, OscillationEnclosure]:
    """Certify original non-polynomial PDE energy error with outward RT0 + osc_K."""
    osc = bound_cell_oscillation(bm, source_fn, p0_loads)
    cert = batch_check_rt0(
        bm,
        None,
        primal,
        flux,
        diffusion=diffusion,
        loads=p0_loads,
        epsilon=epsilon,
        extra_oscillation_sq=osc.total_osc_sq,
        extra_correction_energy_sq=osc.energy_correction_sq(diffusion),
        digest_inputs=False,
    )
    return cert, osc


def certify_nonpolynomial_rt1(
    bm: BatchMesh,
    face_moments,
    cell_moments,
    primal,
    p0_loads,
    source_fn: Callable[[Jet2Interval, Jet2Interval], Jet2Interval],
    diffusion: float,
    epsilon: float,
) -> tuple[BatchCertificate, OscillationEnclosure]:
    """Certify original non-polynomial PDE energy error with RT1 flux + osc_K."""
    osc = bound_cell_oscillation(bm, source_fn, p0_loads)
    cert = batch_check_rt1(
        bm,
        (face_moments, cell_moments),
        primal=primal,
        loads=p0_loads,
        diffusion=diffusion,
        epsilon=epsilon,
        extra_oscillation_sq=osc.total_osc_sq,
        extra_correction_energy_sq=osc.energy_correction_sq(diffusion),
    )
    return cert, osc
