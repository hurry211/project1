"""Unit tests for the independent thermal-fluid quadrature & Kolmogorov verifier."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from experiments.thermal_fluid_a100.verify_thermal_fluid import verify_case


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
