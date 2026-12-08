"""Independent Python verifier for OpenCASCADE STEP curved-CAD TMOP PDE quadrature exports."""

from __future__ import annotations

import csv
import gzip
import math
from pathlib import Path
from typing import Any

import numpy as np


EXACT_CAD_AREA = 2.0 - math.pi * (0.20**2 + 0.16**2)


def verify_quadrature_export(csv_path: Path) -> dict[str, Any]:
    """Compute independent area, L2 error, and H1-seminorm error from exported Gauss points."""
    xs: list[float] = []
    ys: list[float] = []
    ws: list[float] = []
    uh: list[float] = []
    gx: list[float] = []
    gy: list[float] = []
    opener = gzip.open if csv_path.suffix == ".gz" else Path.open
    with opener(csv_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            ws.append(float(row["weight"]))
            uh.append(float(row["uh"]))
            gx.append(float(row["grad_x"]))
            gy.append(float(row["grad_y"]))

    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    w = np.asarray(ws, dtype=np.float64)
    u = np.asarray(uh, dtype=np.float64)
    dux = np.asarray(gx, dtype=np.float64)
    duy = np.asarray(gy, dtype=np.float64)

    u_exact = np.sin(math.pi * x) * np.cos(math.pi * y) + 0.35 * x * x + 0.25 * y
    dux_exact = math.pi * np.cos(math.pi * x) * np.cos(math.pi * y) + 0.70 * x
    duy_exact = -math.pi * np.sin(math.pi * x) * np.sin(math.pi * y) + 0.25
    kappa = 1.0 + 0.25 * x + 0.15 * y

    area = float(np.sum(w))
    l2_err = math.sqrt(float(np.sum(w * (u - u_exact) ** 2)))
    h1_semi_err = math.sqrt(
        float(np.sum(w * kappa * ((dux - dux_exact) ** 2 + (duy - duy_exact) ** 2)))
    )
    return {
        "n_qpts": int(len(x)),
        "integrated_area": area,
        "exact_cad_area": EXACT_CAD_AREA,
        "area_abs_error": abs(area - EXACT_CAD_AREA),
        "independent_l2_error": l2_err,
        "independent_h1_semi_error": h1_semi_err,
    }
