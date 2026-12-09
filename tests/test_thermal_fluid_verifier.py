"""Unit tests for the independent thermal-fluid quadrature & Kolmogorov verifier."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from experiments.thermal_fluid_a100.verify_thermal_fluid import (
    recompute_dissipation_from_snapshots,
    save_compressed_q2_snapshots,
    verify_case,
)


def _write_exact_tg_csvs(prefix: Path, n: int, nu: float = 0.05, t_end: float = 0.5):
    decay = math.exp(-2.0 * math.pi * math.pi * nu * t_end)
    decay2 = decay * decay

    def write_field(suffix: str, p: int, fn):
        locs = np.linspace(0.0, 1.0, p + 1)
        rows = []
        for ey in range(n):
            y0, y1 = ey / n, (ey + 1) / n
            for ex in range(n):
                x0, x1 = ex / n, (ex + 1) / n
                vals = []
                for ly in locs:
                    y = y0 + ly * (y1 - y0)
                    for lx in locs:
                        x = x0 + lx * (x1 - x0)
                        vals.extend(fn(x, y))
                rows.append([x0, y0, x1, y1, *vals])
        np.savetxt(f"{prefix}_{suffix}.csv", np.asarray(rows), delimiter=",", fmt="%.16e")

    write_field("u", 2, lambda x, y: [decay * math.sin(math.pi * x) * math.cos(math.pi * y),
                                      -decay * math.cos(math.pi * x) * math.sin(math.pi * y)])
    write_field("p", 1, lambda x, y: [0.0])
    write_field("T", 2, lambda x, y: [math.exp(-t_end) * math.sin(math.pi * x) * math.sin(math.pi * y)])


def test_verify_case_computes_exact_dissipation_and_kolmogorov_scale(tmp_path: Path):
    n = 16
    nu = 0.05
    t_end = 0.5
    prefix = tmp_path / "nominal_n16_s256"
    _write_exact_tg_csvs(prefix, n, nu=nu, t_end=t_end)

    diss_exact = 0.25 * (1.0 - math.exp(-4.0 * math.pi * math.pi * nu * t_end))
    res = verify_case(prefix, n, 256, "nominal", nu, 0.1, diss_exact, diss_exact, t_end=t_end)
    assert res["l2_u"] < 1e-4
    assert res["l2_T"] < 1e-4
    assert res["l2_p"] == 0.0
    assert res["energy_balance_rel_err"] < 1e-3
    assert res["eta_k_rel_err"] < 1e-3


def test_recompute_dissipation_from_midpoint_snapshots(tmp_path: Path):
    n = 8
    nsteps = 16
    nu = 0.05
    t_end = 0.5
    dt = t_end / nsteps
    locs = np.linspace(0.0, 1.0, 3)
    snaps = np.zeros((nsteps, n, n, 3, 3, 2), dtype=np.float64)
    for step in range(nsteps):
        t_mid = (step + 0.5) * dt
        decay = math.exp(-2.0 * math.pi * math.pi * nu * t_mid)
        for ey in range(n):
            y0, y1 = ey / n, (ey + 1) / n
            for ex in range(n):
                x0, x1 = ex / n, (ex + 1) / n
                for jy, ly in enumerate(locs):
                    y = y0 + ly * (y1 - y0)
                    for ix, lx in enumerate(locs):
                        x = x0 + lx * (x1 - x0)
                        snaps[step, ey, ex, jy, ix, 0] = decay * math.sin(math.pi * x) * math.cos(math.pi * y)
                        snaps[step, ey, ex, jy, ix, 1] = -decay * math.cos(math.pi * x) * math.sin(math.pi * y)

    umid_path = tmp_path / "nominal_n8_s16_umid.bin"
    snaps.tofile(umid_path)
    recomp = recompute_dissipation_from_snapshots(umid_path, n, nsteps, nu, t_end=t_end)
    diss_exact = 0.25 * (1.0 - math.exp(-4.0 * math.pi * math.pi * nu * t_end))
    assert abs(recomp - diss_exact) / diss_exact < 2e-3

    npz_path = tmp_path / "nominal_n8_s16_umid_q2.npz"
    save_compressed_q2_snapshots(umid_path, npz_path, n, nsteps)
    recomp_npz = recompute_dissipation_from_snapshots(npz_path, n, nsteps, nu, t_end=t_end)
    assert math.isclose(recomp_npz, recomp, rel_tol=0.0, abs_tol=1e-15)
