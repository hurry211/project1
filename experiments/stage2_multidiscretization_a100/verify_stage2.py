"""Independent Python verifier for Stage-2 multi-discretization & coupled A100 experiments (no MFEM)."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


AGREEMENT_TOL = 1e-6
NEGATIVE_FACTOR = 10.0


def cases():
    # M1: H(curl) + AMS on 3D unit cube
    for order in (1, 2):
        for n in (4, 8, 16):
            yield f"hcurl-p{order}-n{n}", "hcurl", n, order, "nominal"
    yield "hcurl-neg-p2-n8", "hcurl", 8, 2, "wrong-mass"

    # M2: H(div) + ADS on 3D unit cube
    for order in (1, 2):
        for n in (4, 8, 16):
            yield f"hdiv-p{order}-n{n}", "hdiv", n, order, "nominal"
    yield "hdiv-neg-p1-n8", "hdiv", 8, 1, "wrong-alpha"

    # M3: DG (L2 SIPG) variable diffusion on 2D unit square
    for order in (1, 2):
        for n in (8, 16, 32, 64):
            yield f"dg-p{order}-n{n}", "dg", n, order, "nominal"
    yield "dg-neg-p2-n32", "dg", 32, 2, "wrong-coeff"

    # M4: Nonlinear diffusion Newton-Krylov on 2D unit square
    for order in (1, 2):
        for n in (8, 16, 32, 64):
            yield f"nonlinear-p{order}-n{n}", "nonlinear", n, order, "nominal"
    yield "nonlinear-neg-p2-n32", "nonlinear", 32, 2, "linearized-bug"

    # M5: Non-symmetric 2-field strongly coupled BlockOperator + GMRES on 2D unit square
    for order in (1, 2):
        for n in (8, 16, 32, 64):
            yield f"coupled-p{order}-n{n}", "coupled", n, order, "nominal"
    yield "coupled-neg-p2-n32", "coupled", 32, 2, "decoupled-bug"


def _quadrature_2d(n, p):
    pts, wts = np.polynomial.legendre.leggauss(10)
    r, w = (pts + 1.0) / 2.0, wts / 2.0
    locs = np.linspace(0.0, 1.0, p + 1)
    basis = np.ones((len(r), p + 1))
    for i, a in enumerate(locs):
        for j, b in enumerate(locs):
            if i != j:
                basis[:, i] *= (r - b) / (a - b)
    coords = (np.arange(n)[:, None] + r[None, :]) / n
    return basis, coords, w


def _read_scalar_2d(path, n, p, allow_discontinuous=False):
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if raw.shape != (n * n, 4 + (p + 1) ** 2) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid 2D scalar table in {path}")
    origin = np.rint(raw[:, :2] * n).astype(int)
    if (np.any(origin < 0) or np.any(origin >= n)
            or np.unique(origin, axis=0).shape[0] != n * n
            or not np.allclose(raw[:, :2], origin / n, rtol=0, atol=2e-14)
            or not np.allclose(raw[:, 2:4], (origin + 1) / n, rtol=0, atol=2e-14)):
        raise ValueError(f"Invalid mesh geometry in {path}")
    order = np.lexsort((origin[:, 0], origin[:, 1]))
    nodes = raw[order, 4:].reshape(n, n, p + 1, p + 1)
    jump_x = float(np.max(np.abs(nodes[:, :-1, :, -1] - nodes[:, 1:, :, 0]))) if n > 1 else 0.0
    jump_y = float(np.max(np.abs(nodes[:-1, :, -1, :] - nodes[1:, :, 0, :]))) if n > 1 else 0.0
    max_jump = max(jump_x, jump_y)
    if not allow_discontinuous and max_jump > 2e-13:
        raise ValueError(f"Unexpected discontinuity {max_jump} in conforming field {path}")
    return nodes, max_jump


def _l2_2d(nodes, n, p, exact_fn):
    basis, coords, w = _quadrature_2d(n, p)
    x, y = coords[None, :, None, :], coords[:, None, :, None]
    exact = exact_fn(x, y)
    vals = np.einsum("ai,xyij,bj->xyab", basis, nodes, basis, optimize=True)
    sq = np.einsum("xyab,a,b->", (vals - exact) ** 2, w, w, optimize=True)
    return float(np.sqrt(sq) / n)


def _l2_vector_3d(path, n, exact_fn):
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if raw.shape != (n ** 3 * 125, 7) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid 3D vector quadrature export in {path}")
    x, y, z, w = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
    if not math.isclose(float(np.sum(w)), 1.0, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"3D quadrature weights do not sum to unit volume in {path}")
    exact = exact_fn(x, y, z)
    diff_sq = np.sum((raw[:, 4:7] - exact) ** 2, axis=1)
    return float(np.sqrt(np.sum(w * diff_sq)))


def _parse_log(path, mode):
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [line.split(",") for line in lines if line.startswith(f"stage2,{mode},")]
    if len(rows) != 1:
        raise ValueError(f"Expected 1 summary row in {path}, found {len(rows)}")
    r = rows[0]
    newton_hist = [float(line.split(",")[2]) for line in lines if line.startswith("newton_step,")]
    if mode == "coupled":
        return {
            "dofs": int(r[5]),
            "iterations": int(r[6]),
            "residual": float(r[7]),
            "mfem_l2_T": float(r[8]),
            "mfem_l2_C": float(r[9]),
            "solve_s": float(r[10]),
        }
    return {
        "dofs": int(r[5]),
        "iterations": int(r[6]),
        "residual": float(r[7]),
        "mfem_l2": float(r[8]),
        "solve_s": float(r[9]),
        "newton_history": newton_hist,
    }


def analyze(root: Path):
    exact_E = lambda x, y, z: np.column_stack([
        np.sin(np.pi * y) * np.sin(np.pi * z),
        np.sin(np.pi * z) * np.sin(np.pi * x),
        np.sin(np.pi * x) * np.sin(np.pi * y),
    ])
    exact_F = lambda x, y, z: np.column_stack([
        np.sin(np.pi * x) * np.cos(np.pi * y) * np.cos(np.pi * z),
        np.cos(np.pi * x) * np.sin(np.pi * y) * np.cos(np.pi * z),
        np.cos(np.pi * x) * np.cos(np.pi * y) * np.sin(np.pi * z),
    ])
    exact_sin = lambda x, y: np.sin(np.pi * x) * np.sin(np.pi * y)
    exact_sin2x = lambda x, y: np.sin(2.0 * np.pi * x) * np.sin(np.pi * y)

    records = {}
    for label, mode, n, order, variant in cases():
        log_path = root / "raw" / f"{label}.log"
        m = _parse_log(log_path, mode)
        rec = {"case": label, "mode": mode, "n": n, "order": order, "variant": variant, **m}

        if mode == "hcurl":
            ind = _l2_vector_3d(root / "fields" / f"{label}.csv", n, exact_E)
            rel_diff = abs(ind - m["mfem_l2"]) / ind
            rec.update({"independent_l2": ind, "relative_diff": rel_diff,
                        "verified": rel_diff <= AGREEMENT_TOL and m["residual"] <= 1e-10})
        elif mode == "hdiv":
            ind = _l2_vector_3d(root / "fields" / f"{label}.csv", n, exact_F)
            rel_diff = abs(ind - m["mfem_l2"]) / ind
            rec.update({"independent_l2": ind, "relative_diff": rel_diff,
                        "verified": rel_diff <= AGREEMENT_TOL and m["residual"] <= 1e-10})
        elif mode in ("dg", "nonlinear"):
            nodes, jump = _read_scalar_2d(
                root / "fields" / f"{label}.csv", n, order, allow_discontinuous=(mode == "dg")
            )
            ind = _l2_2d(nodes, n, order, exact_sin)
            rel_diff = abs(ind - m["mfem_l2"]) / ind
            rec.update({"independent_l2": ind, "relative_diff": rel_diff, "max_jump": jump,
                        "verified": rel_diff <= AGREEMENT_TOL and m["residual"] <= 1e-10})
        elif mode == "coupled":
            nodes_T, _ = _read_scalar_2d(root / "fields" / f"{label}_T.csv", n, order)
            nodes_C, _ = _read_scalar_2d(root / "fields" / f"{label}_C.csv", n, order)
            ind_T = _l2_2d(nodes_T, n, order, exact_sin)
            ind_C = _l2_2d(nodes_C, n, order, exact_sin2x)
            rd_T = abs(ind_T - m["mfem_l2_T"]) / ind_T
            rd_C = abs(ind_C - m["mfem_l2_C"]) / ind_C
            rec.update({
                "independent_l2_T": ind_T, "independent_l2_C": ind_C,
                "relative_diff": max(rd_T, rd_C),
                "verified": max(rd_T, rd_C) <= AGREEMENT_TOL and m["residual"] <= 1e-10,
            })
        records[label] = rec

    # Check convergence orders & negative controls for all 5 pillars
    pillar_summary = {}

    def _rates(labels, key="independent_l2"):
        errs = [records[k][key] for k in labels]
        return [math.log2(a / b) for a, b in zip(errs, errs[1:])]

    for mode, ns, min_p1, min_p2, neg_lbl, pos_lbl in (
        ("hcurl", (4, 8, 16), 0.95, 1.90, "hcurl-neg-p2-n8", "hcurl-p2-n8"),
        ("hdiv", (4, 8, 16), 0.95, 1.90, "hdiv-neg-p1-n8", "hdiv-p1-n8"),
        ("dg", (8, 16, 32, 64), 1.90, 2.85, "dg-neg-p2-n32", "dg-p2-n32"),
        ("nonlinear", (8, 16, 32, 64), 1.90, 2.85, "nonlinear-neg-p2-n32", "nonlinear-p2-n32"),
    ):
        r1 = _rates([f"{mode}-p1-n{n}" for n in ns])
        r2 = _rates([f"{mode}-p2-n{n}" for n in ns])
        ratio = records[neg_lbl]["independent_l2"] / records[pos_lbl]["independent_l2"]
        all_ver = all(r["verified"] for r in records.values() if r["mode"] == mode)
        passed = all_ver and r1[-1] >= min_p1 and r2[-1] >= min_p2 and ratio >= NEGATIVE_FACTOR
        pillar_summary[mode] = {
            "p1_finest_order": r1[-1], "p2_finest_order": r2[-1],
            "negative_error_ratio": ratio, "negative_rejected": ratio >= NEGATIVE_FACTOR,
            "status": "DONE" if passed else "FAILED",
        }

    # Coupled 2-field pillar
    r1_T = _rates([f"coupled-p1-n{n}" for n in (8, 16, 32, 64)], "independent_l2_T")
    r1_C = _rates([f"coupled-p1-n{n}" for n in (8, 16, 32, 64)], "independent_l2_C")
    r2_T = _rates([f"coupled-p2-n{n}" for n in (8, 16, 32, 64)], "independent_l2_T")
    r2_C = _rates([f"coupled-p2-n{n}" for n in (8, 16, 32, 64)], "independent_l2_C")
    ratio_T = records["coupled-neg-p2-n32"]["independent_l2_T"] / records["coupled-p2-n32"]["independent_l2_T"]
    ratio_C = records["coupled-neg-p2-n32"]["independent_l2_C"] / records["coupled-p2-n32"]["independent_l2_C"]
    all_ver_c = all(r["verified"] for r in records.values() if r["mode"] == "coupled")
    passed_c = (
        all_ver_c and min(r1_T[-1], r1_C[-1]) >= 1.90 and min(r2_T[-1], r2_C[-1]) >= 2.85
        and min(ratio_T, ratio_C) >= NEGATIVE_FACTOR
    )
    pillar_summary["coupled"] = {
        "p1_finest_order_T": r1_T[-1], "p1_finest_order_C": r1_C[-1],
        "p2_finest_order_T": r2_T[-1], "p2_finest_order_C": r2_C[-1],
        "negative_error_ratio_T": ratio_T, "negative_error_ratio_C": ratio_C,
        "negative_rejected": min(ratio_T, ratio_C) >= NEGATIVE_FACTOR,
        "status": "DONE" if passed_c else "FAILED",
    }

    overall = "DONE" if all(p["status"] == "DONE" for p in pillar_summary.values()) else "FAILED"
    verdict = {"status": overall, "pillars": pillar_summary, "runs": list(records.values())}
    (root / "verdicts.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Stage-2 Multi-Discretization, Nonlinear & Coupled A100 Verification Report",
        "",
        "| Pillar | Finest `p=1` Order | Finest `p=2` Order | Negative Control Error Ratio | Negative Rejected | Status |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for mode in ("hcurl", "hdiv", "dg", "nonlinear"):
        p = pillar_summary[mode]
        md.append(
            f"| `{mode}` | {p['p1_finest_order']:.4f} | {p['p2_finest_order']:.4f} | "
            f"{p['negative_error_ratio']:.2f}× | {p['negative_rejected']} | **{p['status']}** |"
        )
    pc = pillar_summary["coupled"]
    md.append(
        f"| `coupled` (T / c) | {pc['p1_finest_order_T']:.4f} / {pc['p1_finest_order_C']:.4f} | "
        f"{pc['p2_finest_order_T']:.4f} / {pc['p2_finest_order_C']:.4f} | "
        f"{pc['negative_error_ratio_T']:.2f}× / {pc['negative_error_ratio_C']:.2f}× | "
        f"{pc['negative_rejected']} | **{pc['status']}** |"
    )
    md.extend(["", f"Overall verdict: **{overall}**."])
    (root / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    out = analyze(parser.parse_args().root)
    print(json.dumps({"status": out["status"], "pillars": out["pillars"]}, indent=2))
    raise SystemExit(out["status"] != "DONE")
