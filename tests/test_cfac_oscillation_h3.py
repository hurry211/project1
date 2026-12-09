"""Tests for PO3 non-polynomial osc_K enclosures and H3 overshoot study."""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import dblquad

from cfac.batch_checker import prepare_mesh_arrays
from cfac.oscillation import (
    Jet2Interval,
    bound_cell_oscillation,
    certify_nonpolynomial_rt0,
    j_cos,
    j_exp,
    j_sin,
    make_p0_loads,
)
from research.cfac.overshoot_h3_study import run_overshoot_h3_study, uniform_arrays


def _f_exp_cos(x: Jet2Interval, y: Jet2Interval) -> Jet2Interval:
    return j_exp(x) * j_cos(3.0 * y)


def test_nonpolynomial_osc_k_strictly_bounds_true_integral_and_scales_o_h():
    # Coarse vs fine grids: osc L2 norm decays asymptotically at O(h) while enclosing exact integral
    norms = []
    for n in (4, 8, 16, 32):
        bm = prepare_mesh_arrays(*uniform_arrays(n))
        p0 = make_p0_loads(bm, _f_exp_cos)
        osc = bound_cell_oscillation(bm, _f_exp_cos, p0)
        norms.append(math.sqrt(osc.total_osc_sq))
        assert osc.total_osc_sq > 0.0

        # Direct Gauss-Legendre verification on cell 0 (triangle (0,0)-(1/n,0)-(1/n,1/n))
        h = 1.0 / n
        exact_cell0, _ = dblquad(
            lambda y, x: (math.exp(x) * math.cos(3.0 * y) - p0[0]) ** 2,
            0.0,
            h,
            lambda x: 0.0,
            lambda x: x,
            epsabs=1e-12,
            epsrel=1e-10,
        )
        assert osc.cell_osc_upper_sq[0] >= exact_cell0

    # Asymptotic halving (n=8->16->32) shrinks ||f - f_h||_{L^2} bound by ~2x
    assert 1.85 <= norms[1] / norms[2] <= 2.20
    assert 1.85 <= norms[2] / norms[3] <= 2.20


def test_certify_nonpolynomial_rt0_includes_oscillation_in_upper_bound():
    bm = prepare_mesh_arrays(*uniform_arrays(6))
    p0 = make_p0_loads(bm, _f_exp_cos)
    primal = np.zeros(bm.vertices.lo.shape[0], dtype=np.float64)
    flux = np.zeros(bm.edge_pairs.shape[0], dtype=np.float64)
    cert, osc = certify_nonpolynomial_rt0(bm, primal, flux, p0, _f_exp_cos, 1.0, 10.0)
    assert cert.status == "CERTIFIED"
    assert cert.oscillation_sq >= osc.total_osc_sq
    assert cert.accepted is True


def test_h3_overshoot_law_zero_false_acceptances():
    res = run_overshoot_h3_study(n_tols=48)
    assert res["total_checks"] > 400
    assert res["false_acceptances"] == 0
    for fam in res["families"].values():
        assert fam["tiers"]["amg_rt1"]["inflation_geom_mean_I"] < fam["tiers"]["local_rt0"]["inflation_geom_mean_I"]
        # Better certificate (amg_rt1) lowers empirical extra-step rate relative to coarse local_rt0
        assert (
            fam["tiers"]["amg_rt1"]["empirical_extra_prob"]
            <= fam["tiers"]["local_rt0"]["empirical_extra_prob"] + 1e-9
        )
