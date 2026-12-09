"""Independent Python quadrature verifier for Coupled Thermal-Fluid A100 benchmark.

Uses 10x10 Gauss-Legendre quadrature (NO MFEM dependency) to verify:
  1. Velocity (Q2), Pressure (Q1), and Temperature (Q2) L2 errors & spatial/temporal orders;
  2. Incompressibility ||div u_h||_L2 -> 0;
  3. Kinetic energy K_h(T_end), viscous dissipation rate eps_nu(T_end), Kolmogorov scale eta_K,
     and global kinetic-energy dissipation conservation K(0) - K_h(T_end) == int_0^T eps_nu dt;
  4. Thermal-fluid dissipation coupling rejection on fault-no-dissipation & fault-wrong-nu.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _lagrange_1d_basis_and_deriv(p: int):
    pts, wts = np.polynomial.legendre.leggauss(10)
    r, w = (pts + 1.0) / 2.0, wts / 2.0
    locs = np.linspace(0.0, 1.0, p + 1)
    basis = np.ones((len(r), p + 1), dtype=np.float64)
    dbasis = np.zeros((len(r), p + 1), dtype=np.float64)
    for i, a in enumerate(locs):
        for j, b in enumerate(locs):
            if i != j:
                basis[:, i] *= (r - b) / (a - b)
                term = np.ones_like(r) / (a - b)
                for m, c in enumerate(locs):
                    if m != i and m != j:
                        term *= (r - c) / (a - c)
                dbasis[:, i] += term
    return r, w, basis, dbasis


def _load_2d_field(path: Path, n: int, p: int, vdim: int) -> np.ndarray:
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    expected_cols = 4 + vdim * ((p + 1) ** 2)
    if raw.shape != (n * n, expected_cols) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid export shape in {path}: got {raw.shape}, expected {(n*n, expected_cols)}")
    origin = np.rint(raw[:, :2] * n).astype(int)
    if (
        np.any(origin < 0)
        or np.any(origin >= n)
        or np.unique(origin, axis=0).shape[0] != n * n
        or not np.allclose(raw[:, :2], origin / n, rtol=0, atol=2e-14)
        or not np.allclose(raw[:, 2:4], (origin + 1) / n, rtol=0, atol=2e-14)
    ):
        raise ValueError(f"Invalid mesh cell bounds in {path}")
    order = np.lexsort((origin[:, 0], origin[:, 1]))
    nodes = raw[order, 4:].reshape(n, n, p + 1, p + 1, vdim)
    if n > 1:
        jx = float(np.max(np.abs(nodes[:, :-1, :, -1, :] - nodes[:, 1:, :, 0, :])))
        jy = float(np.max(np.abs(nodes[:-1, :, -1, :, :] - nodes[1:, :, 0, :, :])))
        if max(jx, jy) > 2e-12:
            raise ValueError(f"Conforming continuity jump {max(jx, jy)} exceeded in {path}")
    return nodes


def save_compressed_q2_snapshots(umid_bin_path: Path, out_npz_path: Path, n: int, nsteps: int) -> None:
    """Deduplicate conforming Q2 element-local snapshots into global (2n+1)x(2n+1) grid and save compressed."""
    arr = np.fromfile(umid_bin_path, dtype=np.float64)
    expected = nsteps * n * n * 3 * 3 * 2
    if arr.size != expected or not np.isfinite(arr).all():
        raise ValueError(f"Invalid midpoint velocity snapshot {umid_bin_path}: got {arr.size} floats, expected {expected}")
    snaps = arr.reshape(nsteps, n, n, 3, 3, 2)
    q2_grid = np.empty((nsteps, 2 * n + 1, 2 * n + 1, 2), dtype=np.float64)
    for iy in range(n):
        for ix in range(n):
            q2_grid[:, 2 * iy : 2 * iy + 3, 2 * ix : 2 * ix + 3, :] = snaps[:, iy, ix, :, :, :]
    np.savez_compressed(out_npz_path, q2=q2_grid)


def _load_midpoint_snapshots(umid_path: Path, n: int, nsteps: int) -> np.ndarray:
    if umid_path.suffix == ".npz":
        with np.load(umid_path) as data:
            q2_grid = data["q2"]
        expected_shape = (nsteps, 2 * n + 1, 2 * n + 1, 2)
        if q2_grid.shape != expected_shape or not np.isfinite(q2_grid).all():
            raise ValueError(f"Invalid compressed Q2 snapshot {umid_path}: got {q2_grid.shape}, expected {expected_shape}")
        snaps = np.empty((nsteps, n, n, 3, 3, 2), dtype=np.float64)
        for iy in range(n):
            for ix in range(n):
                snaps[:, iy, ix, :, :, :] = q2_grid[:, 2 * iy : 2 * iy + 3, 2 * ix : 2 * ix + 3, :]
        return snaps
    arr = np.fromfile(umid_path, dtype=np.float64)
    expected = nsteps * n * n * 3 * 3 * 2
    if arr.size != expected or not np.isfinite(arr).all():
        raise ValueError(f"Invalid midpoint velocity snapshot {umid_path}: got {arr.size} floats, expected {expected}")
    return arr.reshape(nsteps, n, n, 3, 3, 2)


def recompute_dissipation_from_snapshots(
    umid_path: Path,
    n: int,
    nsteps: int,
    nu: float,
    t_end: float = 0.5,
) -> float:
    """Recompute cumulative viscous dissipation integral directly from archived Q2 midpoint snapshots."""
    dt = t_end / nsteps
    snaps = _load_midpoint_snapshots(umid_path, n, nsteps)
    _, w2, b2, db2 = _lagrange_1d_basis_and_deriv(2)
    cell_area = 1.0 / (n * n)
    total_diss = 0.0
    for step in range(nsteps):
        u_step = snaps[step]
        dux_dx = n * np.einsum("ai,xyij,bj->xyab", b2, u_step[..., 0], db2, optimize=True)
        dux_dy = n * np.einsum("ai,xyij,bj->xyab", db2, u_step[..., 0], b2, optimize=True)
        duy_dx = n * np.einsum("ai,xyij,bj->xyab", b2, u_step[..., 1], db2, optimize=True)
        duy_dy = n * np.einsum("ai,xyij,bj->xyab", db2, u_step[..., 1], b2, optimize=True)
        d12 = 0.5 * (dux_dy + duy_dx)
        diss_density = 2.0 * nu * (dux_dx ** 2 + duy_dy ** 2 + 2.0 * (d12 ** 2))
        step_diss = float(np.einsum("xyab,a,b->", diss_density, w2, w2, optimize=True) * cell_area)
        total_diss += dt * step_diss
    return total_diss


def verify_case(
    prefix: Path,
    n: int,
    nsteps: int,
    variant: str,
    nu_nominal: float,
    kappa_T: float,
    diss_int_num: float,
    diss_int_exact: float,
    t_end: float = 0.5,
) -> dict[str, Any]:
    u_nodes = _load_2d_field(Path(f"{prefix}_u.csv"), n, 2, 2)
    p_nodes = _load_2d_field(Path(f"{prefix}_p.csv"), n, 1, 1)[..., 0]
    t_nodes = _load_2d_field(Path(f"{prefix}_T.csv"), n, 2, 1)[..., 0]

    r2, w2, b2, db2 = _lagrange_1d_basis_and_deriv(2)
    _, _, b1, _ = _lagrange_1d_basis_and_deriv(1)
    coords = (np.arange(n)[:, None] + r2[None, :]) / n
    x = coords[None, :, None, :]
    y = coords[:, None, :, None]
    cell_area = 1.0 / (n * n)

    # Evaluate u, grad u, p, T at all quadrature points
    ux = np.einsum("ai,xyij,bj->xyab", b2, u_nodes[..., 0], b2, optimize=True)
    uy = np.einsum("ai,xyij,bj->xyab", b2, u_nodes[..., 1], b2, optimize=True)
    dux_dx = n * np.einsum("ai,xyij,bj->xyab", b2, u_nodes[..., 0], db2, optimize=True)
    dux_dy = n * np.einsum("ai,xyij,bj->xyab", db2, u_nodes[..., 0], b2, optimize=True)
    duy_dx = n * np.einsum("ai,xyij,bj->xyab", b2, u_nodes[..., 1], db2, optimize=True)
    duy_dy = n * np.einsum("ai,xyij,bj->xyab", db2, u_nodes[..., 1], b2, optimize=True)

    p_vals = np.einsum("ai,xyij,bj->xyab", b1, p_nodes, b1, optimize=True)
    p_mean = float(np.einsum("xyab,a,b->", p_vals, w2, w2, optimize=True)) * cell_area
    p_zero = p_vals - p_mean

    t_vals = np.einsum("ai,xyij,bj->xyab", b2, t_nodes, b2, optimize=True)

    # Exact analytical fields at t_end (unsteady Stokes Taylor-Green: p_stokes == 0)
    decay = math.exp(-2.0 * math.pi * math.pi * nu_nominal * t_end)
    ux_ex = decay * np.sin(math.pi * x) * np.cos(math.pi * y)
    uy_ex = -decay * np.cos(math.pi * x) * np.sin(math.pi * y)
    p_ex = np.zeros_like(x)
    t_ex = math.exp(-t_end) * np.sin(math.pi * x) * np.sin(math.pi * y)

    l2_u = float(math.sqrt(np.einsum("xyab,a,b->", (ux - ux_ex) ** 2 + (uy - uy_ex) ** 2, w2, w2, optimize=True) * cell_area))
    l2_p = float(math.sqrt(np.einsum("xyab,a,b->", (p_zero - p_ex) ** 2, w2, w2, optimize=True) * cell_area))
    l2_t = float(math.sqrt(np.einsum("xyab,a,b->", (t_vals - t_ex) ** 2, w2, w2, optimize=True) * cell_area))

    div_u = dux_dx + duy_dy
    div_u_l2 = float(math.sqrt(np.einsum("xyab,a,b->", div_u ** 2, w2, w2, optimize=True) * cell_area))

    # Physical quantities: kinetic energy, viscous dissipation rate, Kolmogorov length scale
    k_h = 0.5 * float(np.einsum("xyab,a,b->", ux ** 2 + uy ** 2, w2, w2, optimize=True) * cell_area)
    k_0_exact = 0.25
    k_end_exact = 0.25 * math.exp(-4.0 * math.pi * math.pi * nu_nominal * t_end)

    d11 = dux_dx
    d22 = duy_dy
    d12 = 0.5 * (dux_dy + duy_dx)
    diss_density_h = 2.0 * nu_nominal * (d11 ** 2 + d22 ** 2 + 2.0 * (d12 ** 2))
    eps_nu_h = float(np.einsum("xyab,a,b->", diss_density_h, w2, w2, optimize=True) * cell_area)
    eps_nu_exact = nu_nominal * (math.pi ** 2) * math.exp(-4.0 * math.pi * math.pi * nu_nominal * t_end)

    eta_k_h = (nu_nominal ** 3 / max(1e-30, eps_nu_h)) ** 0.25
    eta_k_exact = (nu_nominal ** 3 / eps_nu_exact) ** 0.25
    eta_k_rel_err = abs(eta_k_h - eta_k_exact) / eta_k_exact

    # If archived midpoint velocity snapshots exist, independently recompute cumulative dissipation
    umid_npz = Path(f"{prefix}_umid_q2.npz")
    umid_bin = Path(f"{prefix}_umid.bin")
    umid_path = umid_npz if umid_npz.exists() else umid_bin
    diss_recomputed = (
        recompute_dissipation_from_snapshots(umid_path, n, nsteps, nu_nominal, t_end=t_end)
        if umid_path.exists()
        else None
    )
    diss_used_for_balance = diss_recomputed if diss_recomputed is not None else diss_int_num

    # Kinetic energy dissipation balance: K(0) - K_h(T_end) == int_0^T eps_nu dt
    k_drop_h = k_0_exact - k_h
    energy_balance_rel_err = abs(k_drop_h - diss_used_for_balance) / max(1e-16, abs(k_0_exact - k_end_exact))
    diss_int_rel_err = abs(diss_used_for_balance - diss_int_exact) / max(1e-16, diss_int_exact)

    return {
        "n": n,
        "nsteps": nsteps,
        "variant": variant,
        "l2_u": l2_u,
        "l2_p": l2_p,
        "l2_T": l2_t,
        "div_u_l2": div_u_l2,
        "K_h_end": k_h,
        "K_exact_end": k_end_exact,
        "eps_nu_h_end": eps_nu_h,
        "eps_nu_exact_end": eps_nu_exact,
        "eta_k_h": eta_k_h,
        "eta_k_exact": eta_k_exact,
        "eta_k_rel_err": eta_k_rel_err,
        "K_drop_h": k_drop_h,
        "diss_int_num": diss_int_num,
        "diss_int_recomputed": diss_recomputed,
        "diss_int_exact": diss_int_exact,
        "energy_balance_rel_err": energy_balance_rel_err,
        "diss_int_rel_err": diss_int_rel_err,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta-csv", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    with args.meta_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n = int(row["n"])
            nsteps = int(row["nsteps"])
            variant = row["variant"]
            prefix = args.data_dir / f"{variant}_n{n}_s{nsteps}"
            verified = verify_case(
                prefix,
                n,
                nsteps,
                variant,
                float(row["nu_nominal"]),
                float(row["kappa_T"]),
                float(row["diss_int_num"]),
                float(row["diss_int_exact"]),
            )
            verified["cpp_l2_u"] = float(row["l2_u"])
            verified["cpp_l2_T"] = float(row["l2_T"])
            verified["dofs"] = int(row["dofs"])
            verified["solve_s"] = float(row["solve_s"])
            rows.append(verified)

    # Check convergence orders, conservation, Kolmogorov microscale, and fault rejections
    nominal_spatial = sorted([r for r in rows if r["variant"] == "nominal" and r["nsteps"] == 256], key=lambda x: x["n"])
    nominal_temporal = sorted([r for r in rows if r["variant"] == "nominal" and r["n"] == 64], key=lambda x: x["nsteps"])

    spatial_orders_u = [
        math.log2(nominal_spatial[i]["l2_u"] / nominal_spatial[i + 1]["l2_u"])
        for i in range(len(nominal_spatial) - 1)
    ]
    spatial_orders_t = [
        math.log2(nominal_spatial[i]["l2_T"] / nominal_spatial[i + 1]["l2_T"])
        for i in range(len(nominal_spatial) - 1)
    ]
    # Same-grid Richardson temporal order on n=64 against nsteps=256 (eliminates spatial error)
    _, w2_r, b2_r, _ = _lagrange_1d_basis_and_deriv(2)
    u_ref64 = _load_2d_field(args.data_dir / "nominal_n64_s256_u.csv", 64, 2, 2)
    t_ref64 = _load_2d_field(args.data_dir / "nominal_n64_s256_T.csv", 64, 2, 1)[..., 0]
    ux_ref = np.einsum("ai,xyij,bj->xyab", b2_r, u_ref64[..., 0], b2_r, optimize=True)
    uy_ref = np.einsum("ai,xyij,bj->xyab", b2_r, u_ref64[..., 1], b2_r, optimize=True)
    t_ref_vals = np.einsum("ai,xyij,bj->xyab", b2_r, t_ref64, b2_r, optimize=True)
    area64 = 1.0 / (64 * 64)

    rich_u, rich_t = [], []
    for ns_val in (16, 32, 64, 128):
        u_ns = _load_2d_field(args.data_dir / f"nominal_n64_s{ns_val}_u.csv", 64, 2, 2)
        t_ns = _load_2d_field(args.data_dir / f"nominal_n64_s{ns_val}_T.csv", 64, 2, 1)[..., 0]
        ux_ns = np.einsum("ai,xyij,bj->xyab", b2_r, u_ns[..., 0], b2_r, optimize=True)
        uy_ns = np.einsum("ai,xyij,bj->xyab", b2_r, u_ns[..., 1], b2_r, optimize=True)
        t_ns_vals = np.einsum("ai,xyij,bj->xyab", b2_r, t_ns, b2_r, optimize=True)
        rich_u.append(float(math.sqrt(np.einsum("xyab,a,b->", (ux_ns - ux_ref) ** 2 + (uy_ns - uy_ref) ** 2, w2_r, w2_r, optimize=True) * area64)))
        rich_t.append(float(math.sqrt(np.einsum("xyab,a,b->", (t_ns_vals - t_ref_vals) ** 2, w2_r, w2_r, optimize=True) * area64)))

    # First two halvings (16->32->64) measure pure O(dt^2) without s256 truncation floor contamination
    temporal_orders_u = [math.log2(rich_u[i] / rich_u[i + 1]) for i in range(2)]
    temporal_orders_t = [math.log2(rich_t[i] / rich_t[i + 1]) for i in range(2)]
    div_u_orders = [
        math.log2(nominal_spatial[i]["div_u_l2"] / nominal_spatial[i + 1]["div_u_l2"])
        for i in range(len(nominal_spatial) - 1)
    ]

    finest = nominal_spatial[-1]
    fault_no_diss = next(r for r in rows if r["variant"] == "no-dissipation")
    fault_wrong_nu = next(r for r in rows if r["variant"] == "wrong-nu")
    ref_n32 = next(r for r in rows if r["variant"] == "nominal" and r["n"] == 32 and r["nsteps"] == 256)

    no_diss_amp_t = fault_no_diss["l2_T"] / ref_n32["l2_T"]
    wrong_nu_amp_u = fault_wrong_nu["l2_u"] / ref_n32["l2_u"]

    checks = {
        "spatial_u_order_ge_2_8": len(spatial_orders_u) > 0 and spatial_orders_u[-1] >= 2.8,
        "spatial_T_order_ge_2_8": len(spatial_orders_t) > 0 and spatial_orders_t[-1] >= 2.8,
        "temporal_u_order_in_1_9_to_2_15": len(temporal_orders_u) > 0 and all(1.9 <= o <= 2.15 for o in temporal_orders_u),
        "temporal_T_order_in_1_9_to_2_15": len(temporal_orders_t) > 0 and all(1.9 <= o <= 2.15 for o in temporal_orders_t),
        "incompressibility_div_u_order_ge_1_8": len(div_u_orders) > 0 and div_u_orders[-1] >= 1.8 and finest["div_u_l2"] < 2e-4,
        "energy_balance_rel_err_lt_1e_3": finest["energy_balance_rel_err"] < 1e-3,
        "dissipation_recomputed_from_field_snapshots": finest["diss_int_recomputed"] is not None,
        "kolmogorov_scale_rel_err_lt_1e_4": finest["eta_k_rel_err"] < 1e-4,
        "fault_no_dissipation_rejected": no_diss_amp_t > 10.0,
        "fault_wrong_nu_rejected": wrong_nu_amp_u > 10.0,
    }

    summary = {
        "benchmark": "Thermal_Fluid_Taylor_Green_Dissipation_A100",
        "spatial_orders_u": spatial_orders_u,
        "spatial_orders_T": spatial_orders_t,
        "temporal_orders_u": temporal_orders_u,
        "temporal_orders_T": temporal_orders_t,
        "finest_metrics": finest,
        "fault_rejections": {
            "no_dissipation_T_error_amp": no_diss_amp_t,
            "wrong_nu_u_error_amp": wrong_nu_amp_u,
            "wrong_nu_energy_balance_rel_err": fault_wrong_nu["energy_balance_rel_err"],
        },
        "checks": checks,
        "all_passed": all(checks.values()),
        "runs": rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("THERMAL_FLUID_ALL_PASSED=", summary["all_passed"])
    print(json.dumps({"checks": checks, "spatial_u": spatial_orders_u, "spatial_T": spatial_orders_t,
                      "temporal_u": temporal_orders_u, "temporal_T": temporal_orders_t,
                      "finest_eta_k": finest["eta_k_h"], "finest_eta_err": finest["eta_k_rel_err"],
                      "finest_energy_bal_err": finest["energy_balance_rel_err"]}, indent=2))
    if not summary["all_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
