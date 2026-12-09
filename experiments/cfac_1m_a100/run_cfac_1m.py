"""1.05M-DOF CFAC no-truth certification driver (local & Dual-A100 packet mode).

Certifies MFEM 4.10 CUDA + HypreBoomerAMG P1 primal solutions for the non-polynomial
PDE source f(x, y) = exp(x) * cos(3*y) from n=128 (16,129 free DOFs) through
n=320 (101,761 free DOFs, Slide-10 bottleneck comparison) up to n=1024
(1,046,529 free DOFs, 2,097,152 triangles, 3,147,776 edges) without ground truth.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cfac.amg_stream import SAAMGPreconditioner
from cfac.batch_checker import BatchMesh, batch_assess_floor, prepare_mesh_arrays
from cfac.oscillation import Jet2Interval, certify_nonpolynomial_rt0, certify_nonpolynomial_rt1, j_cos, j_exp, make_p0_loads
from cfac.sparse_linear import cg_steps


def _f_exp_cos_jet(x: Jet2Interval, y: Jet2Interval) -> Jet2Interval:
    return j_exp(x) * j_cos(3.0 * y)


def build_uniform_rising_mesh(n: int) -> tuple[np.ndarray, np.ndarray]:
    coords = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)
    xv, yv = np.meshgrid(coords, coords, indexing="xy")
    vertices = np.column_stack((xv.ravel(), yv.ravel()))
    idx = np.arange(n * n, dtype=np.int64)
    j = idx // n
    i = idx % n
    sw = j * (n + 1) + i
    se = sw + 1
    nw = sw + n + 1
    ne = nw + 1
    triangles = np.empty((2 * n * n, 3), dtype=np.int64)
    triangles[0::2] = np.column_stack((sw, se, ne))
    triangles[1::2] = np.column_stack((sw, ne, nw))
    return vertices, triangles


def fast_feasible_rt0_uniform(n: int, bm: BatchMesh, p0_loads: np.ndarray) -> np.ndarray:
    """O(M) vectorized row-prefix-sum equilibrated RT0 flux on n x n rising-diagonal grid.

    Horizontal edges carry zero flux; vertical edges carry cumulative cell loads
    from x=0 toward x=1; diagonal edges balance the upper triangle T2 of each square.
    """
    ne = bm.edge_pairs.shape[0]
    nv = (n + 1)
    area = 0.5 / (n * n)

    f1 = p0_loads[0::2].reshape(n, n)
    f2 = p0_loads[1::2].reshape(n, n)
    vert_flux = np.zeros((n, n + 1), dtype=np.float64)
    vert_flux[:, 1:] = -np.cumsum(area * (f1 + f2), axis=1)
    diag_flux = vert_flux[:, :-1] - area * f2

    # Map structured edge pairs (u < v) into bm.edge_pairs via exact int64 key lookup
    u = bm.edge_pairs[:, 0]
    v = bm.edge_pairs[:, 1]
    diff = v - u
    flux = np.zeros(ne, dtype=np.float64)

    # Vertical edges: diff == n + 1
    v_mask = diff == nv
    vu = u[v_mask]
    vj = vu // nv
    vi = vu % nv
    flux[v_mask] = vert_flux[vj, vi]

    # Diagonal edges: diff == n + 2
    d_mask = diff == (nv + 1)
    du = u[d_mask]
    dj = du // nv
    di = du % nv
    flux[d_mask] = diag_flux[dj, di]
    return flux


def assemble_stiffness_csr(bm: BatchMesh):
    nv = bm.vertices.lo.shape[0]
    area = 0.5 * 0.5 * (bm.twice_area.lo + bm.twice_area.hi)
    g_mid = 0.5 * (bm.grads.lo + bm.grads.hi)
    rows, cols, vals = [], [], []
    for a in range(3):
        na = bm.triangles[:, a]
        ga = g_mid[:, a, :]
        for b in range(3):
            nb = bm.triangles[:, b]
            gb = g_mid[:, b, :]
            rows.append(na)
            cols.append(nb)
            vals.append(area * (ga[:, 0] * gb[:, 0] + ga[:, 1] * gb[:, 1]))
    mat = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nv, nv)).tocsr()
    mat.sum_duplicates()
    return mat


def smooth_rt0_amg(
    bm: BatchMesh,
    k_full,
    flux: np.ndarray,
    *,
    max_iters: int = 32,
    prebuilt_amg: SAAMGPreconditioner | None = None,
) -> tuple[np.ndarray, float, float, int]:
    """Compute divergence-free curl(psi) correction minimizing dual energy via SA-AMG PCG."""
    t0 = perf_counter()
    nv = bm.vertices.lo.shape[0]
    area = 0.5 * 0.5 * (bm.twice_area.lo + bm.twice_area.hi)
    det = 2.0 * area
    pts = 0.5 * (bm.points.lo + bm.points.hi)
    grads = 0.5 * (bm.grads.lo + bm.grads.hi)
    cx = pts[:, :, 0].mean(axis=1)
    cy = pts[:, :, 1].mean(axis=1)

    out_f = np.where(bm.cell_edge_signs > 0, flux[bm.cell_edge_ids], -flux[bm.cell_edge_ids])
    qx = np.sum(out_f * (cx[:, None] - pts[:, :, 0]), axis=1) / det
    qy = np.sum(out_f * (cy[:, None] - pts[:, :, 1]), axis=1) / det

    rhs = np.zeros(nv, dtype=np.float64)
    for v_i in range(3):
        gx = grads[:, v_i, 0]
        gy = grads[:, v_i, 1]
        rhs += np.bincount(bm.triangles[:, v_i], weights=-area * (qx * gy - qy * gx), minlength=nv)

    k_red = k_full[1:, 1:].tocsr()
    amg = prebuilt_amg if prebuilt_amg is not None else SAAMGPreconditioner(k_red)
    setup_s = perf_counter() - t0

    t1 = perf_counter()
    psi_red = np.zeros(nv - 1, dtype=np.float64)
    r0 = float(np.linalg.norm(rhs[1:]))
    iters = 0
    for step, x, r in cg_steps(k_red, rhs[1:], max_iters, amg):
        iters = step
        psi_red = x
        if float(np.linalg.norm(r)) <= 1e-10 * max(1.0, r0):
            break
    solve_s = perf_counter() - t1

    psi = np.zeros(nv, dtype=np.float64)
    psi[1:] = psi_red
    smoothed = flux + (psi[bm.edge_pairs[:, 1]] - psi[bm.edge_pairs[:, 0]])
    return smoothed, setup_s, solve_s, iters


def enrich_rt1_bubbles_cg(bm: BatchMesh, primal: np.ndarray, flux_rt0: np.ndarray, *, max_iters: int = 12):
    """Apply divergence-free quadratic edge-bubble curls without disturbing exact equilibrium."""
    t0 = perf_counter()
    ne = bm.edge_pairs.shape[0]
    m = bm.triangles.shape[0]
    face_m = np.zeros((ne, 2), dtype=np.float64)
    face_m[:, 0] = flux_rt0
    face_m[:, 1] = 0.5 * flux_rt0

    pts = 0.5 * (bm.points.lo + bm.points.hi)
    grads = 0.5 * (bm.grads.lo + bm.grads.hi)
    area = 0.5 * 0.5 * (bm.twice_area.lo + bm.twice_area.hi)
    det = 2.0 * area
    cx = pts[:, :, 0].mean(axis=1)
    cy = pts[:, :, 1].mean(axis=1)
    out_f = np.where(bm.cell_edge_signs > 0, flux_rt0[bm.cell_edge_ids], -flux_rt0[bm.cell_edge_ids])
    qx0 = np.sum(out_f * (cx[:, None] - pts[:, :, 0]), axis=1) / det
    qy0 = np.sum(out_f * (cy[:, None] - pts[:, :, 1]), axis=1) / det
    cell_m = np.column_stack((area * qx0, area * qy0))

    gu_x = np.sum(primal[bm.triangles] * grads[:, :, 0], axis=1)
    gu_y = np.sum(primal[bm.triangles] * grads[:, :, 1], axis=1)
    mid_bary = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])

    b_vals = np.empty((m, 3, 3, 2), dtype=np.float64)
    q_diff = np.empty((m, 3, 2), dtype=np.float64)
    for mp_idx in range(3):
        mx = 0.5 * (pts[:, (mp_idx + 1) % 3, 0] + pts[:, (mp_idx + 2) % 3, 0])
        my = 0.5 * (pts[:, (mp_idx + 1) % 3, 1] + pts[:, (mp_idx + 2) % 3, 1])
        q_diff[:, mp_idx, 0] = np.sum(out_f * (mx[:, None] - pts[:, :, 0]), axis=1) / det - gu_x
        q_diff[:, mp_idx, 1] = np.sum(out_f * (my[:, None] - pts[:, :, 1]), axis=1) / det - gu_y

    for f_local, (vi, vj) in enumerate(((1, 2), (2, 0), (0, 1))):
        cx_i, cy_i = grads[:, vi, 1], -grads[:, vi, 0]
        cx_j, cy_j = grads[:, vj, 1], -grads[:, vj, 0]
        for mp_idx in range(3):
            li, lj = mid_bary[mp_idx, vi], mid_bary[mp_idx, vj]
            b_vals[:, f_local, mp_idx, 0] = 4.0 * (li * cx_j + lj * cx_i)
            b_vals[:, f_local, mp_idx, 1] = 4.0 * (li * cy_j + lj * cy_i)

    w = area / 3.0
    rhs = np.zeros(ne, dtype=np.float64)
    rows, cols, vals = [], [], []
    for a in range(3):
        ea = bm.cell_edge_ids[:, a]
        np.add.at(rhs, ea, -np.sum(w[:, None] * np.sum(q_diff * b_vals[:, a], axis=-1), axis=-1))
        for b in range(3):
            eb = bm.cell_edge_ids[:, b]
            kab = np.sum(w[:, None] * np.sum(b_vals[:, a] * b_vals[:, b], axis=-1), axis=-1)
            rows.append(ea)
            cols.append(eb)
            vals.append(kab)

    gram = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ne, ne)).tocsr()
    gram.sum_duplicates()
    inv_diag = 1.0 / np.maximum(gram.diagonal(), 1e-30)
    coeff = np.zeros(ne, dtype=np.float64)
    for _, x, _ in cg_steps(gram, rhs, max_iters, lambda r: inv_diag * r):
        coeff = x

    face_m[:, 1] -= (2.0 / 3.0) * coeff
    for f_local, (vi, vj) in enumerate(((1, 2), (2, 0), (0, 1))):
        c_e = coeff[bm.cell_edge_ids[:, f_local]]
        bx = 4.0 * (grads[:, vj, 1] + grads[:, vi, 1]) / 3.0
        by = -4.0 * (grads[:, vj, 0] + grads[:, vi, 0]) / 3.0
        cell_m[:, 0] += area * c_e * bx
        cell_m[:, 1] += area * c_e * by
    return face_m, cell_m, perf_counter() - t0


def certify_level(
    n: int,
    *,
    primal_prefix: Path | None = None,
    eps_accept: float | None = None,
    eps_tight: float | None = None,
) -> dict:
    """Certify one grid size n from a dual-A100 binary packet or local AMG primal solve."""
    verts, tris = build_uniform_rising_mesh(n)
    t_prep0 = perf_counter()
    bm = prepare_mesh_arrays(verts, tris)
    prep_s = perf_counter() - t_prep0

    if primal_prefix is not None:
        u = np.fromfile(f"{primal_prefix}_u.bin", dtype=np.float64)
        p0_loads = np.fromfile(f"{primal_prefix}_loads.bin", dtype=np.float64)
        if u.size != verts.shape[0] or p0_loads.size != tris.shape[0]:
            raise ValueError(f"Packet size mismatch for n={n}: got u={u.size}, loads={p0_loads.size}")
    else:
        p0_loads = make_p0_loads(bm, _f_exp_cos_jet)
        k_tmp = assemble_stiffness_csr(bm)
        nv = verts.shape[0]
        area = 0.5 / (n * n)
        rhs = np.zeros(nv, dtype=np.float64)
        for a in range(3):
            np.add.at(rhs, tris[:, a], area * p0_loads / 3.0)
        free = bm.free_vertices
        kf = k_tmp[free][:, free].tocsr()
        amg = SAAMGPreconditioner(kf)
        uf = np.zeros(free.size, dtype=np.float64)
        r0 = float(np.linalg.norm(rhs[free]))
        for _, x, r in cg_steps(kf, rhs[free], 30, amg):
            uf = x
            if float(np.linalg.norm(r)) <= 1e-11 * r0:
                break
        u = np.zeros(nv, dtype=np.float64)
        u[free] = uf
        del k_tmp, kf

    k_full = assemble_stiffness_csr(bm)
    t_flux0 = perf_counter()
    q_feas = fast_feasible_rt0_uniform(n, bm, p0_loads)
    feas_s = perf_counter() - t_flux0

    q_amg, stream_setup_s, stream_solve_s, stream_iters = smooth_rt0_amg(bm, k_full, q_feas)
    del k_full

    # Auto-calibrate natural tolerance from n scaling unless specified
    h = 1.0 / n
    eps_tol = float(eps_accept) if eps_accept is not None else max(2.5e-3, 1.5 * h)
    eps_rej = float(eps_tight) if eps_tight is not None else 1e-4

    cert_rt0, osc = certify_nonpolynomial_rt0(bm, u, q_amg, p0_loads, _f_exp_cos_jet, 1.0, eps_tol)
    cert_rt0_tight, _ = certify_nonpolynomial_rt0(bm, u, q_amg, p0_loads, _f_exp_cos_jet, 1.0, eps_rej)

    # RT1 enrichment on all tested grids (including 1.05M DOFs!)
    fm_rt1, cm_rt1, rt1_enrich_s = enrich_rt1_bubbles_cg(bm, u, q_amg)
    cert_rt1, _ = certify_nonpolynomial_rt1(bm, fm_rt1, cm_rt1, u, p0_loads, _f_exp_cos_jet, 1.0, eps_tol)

    # Quick floor assessment (using zero primal trial + quick check on RT0 upper)
    floor = batch_assess_floor(bm, u, q_amg, p0_loads, 1.0, eps_rej, defect_tol=1e-12)

    return {
        "n": n,
        "free_dofs": int(bm.free_vertices.size),
        "vertices": int(verts.shape[0]),
        "triangles": int(tris.shape[0]),
        "edges": int(bm.edge_pairs.shape[0]),
        "mesh_prep_seconds": round(prep_s, 4),
        "feasible_flux_seconds": round(feas_s, 4),
        "amg_stream_setup_seconds": round(stream_setup_s, 4),
        "amg_stream_solve_seconds": round(stream_solve_s, 4),
        "amg_stream_iterations": int(stream_iters),
        "rt0_check_seconds": round(cert_rt0.check_seconds, 4),
        "rt0_gap_norm": round(math.sqrt(cert_rt0.gap_sq), 8),
        "rt0_upper_norm": round(math.sqrt(cert_rt0.upper_sq), 8),
        "rt0_defect_sq": cert_rt0.defect_sq,
        "osc_k_l2_norm": round(math.sqrt(osc.total_osc_sq), 8),
        "rt0_accepted_at_eps": {"epsilon": eps_tol, "accepted": cert_rt0.accepted},
        "rt0_rejected_at_tight_eps": {"epsilon": eps_rej, "accepted": cert_rt0_tight.accepted},
        "rt1_enrich_seconds": round(rt1_enrich_s, 4),
        "rt1_check_seconds": round(cert_rt1.check_seconds, 4),
        "rt1_upper_norm": round(math.sqrt(cert_rt1.upper_sq), 8),
        "rt1_gap_reduction_ratio": round(math.sqrt(cert_rt0.upper_sq / cert_rt1.upper_sq), 4),
        "floor_verdict_at_tight_eps": floor.verdict,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--levels", nargs="+", type=int, default=[128, 256, 320, 512, 1024])
    parser.add_argument("--packet-dir", type=Path, default=None)
    parser.add_argument("--cpp-metrics", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "evidence" / "cfac-1m-overshoot-20261209" / "cfac_1m_scaling.json")
    args = parser.parse_args()

    cpp_by_n = {}
    if args.cpp_metrics is not None and args.cpp_metrics.exists():
        for line in args.cpp_metrics.read_text(encoding="utf-8").splitlines():
            if line.startswith("RESULT,"):
                kv = dict(item.split("=", 1) for item in line.split(",")[1:])
                nv = int(kv["n"])
                cpp_by_n[(nv, kv["device"], int(kv["np"]))] = {
                    "np": int(kv["np"]),
                    "device": kv["device"],
                    "gpu_count": int(kv["gpu_count"]),
                    "iters": int(kv["iters"]),
                    "res_norm": float(kv["res_norm"]),
                    "mesh_s": float(kv["mesh_s"]),
                    "assemble_s": float(kv["assemble_s"]),
                    "amg_setup_s": float(kv["amg_setup_s"]),
                    "solve_s": float(kv["solve_s"]),
                    "gather_s": float(kv["gather_s"]),
                }

    results = []
    for n in args.levels:
        prefix = (args.packet_dir / f"cfac_n{n}") if args.packet_dir is not None else None
        row = certify_level(n, primal_prefix=prefix)
        matching_cpp = [v for (nv, _, _), v in cpp_by_n.items() if nv == n]
        if matching_cpp:
            row["mfem_cpp_runs"] = matching_cpp
        results.append(row)
        print(
            f"n={n} free_dofs={row['free_dofs']} rt0_check_s={row['rt0_check_seconds']} "
            f"rt1_check_s={row['rt1_check_seconds']} rt0_upper={row['rt0_upper_norm']} "
            f"rt1_upper={row['rt1_upper_norm']} amg_iters={row['amg_stream_iterations']}"
        )

    payload = {
        "benchmark": "CFAC_1M_Dual_A100_NoTruth_Certification",
        "source_function": "exp(x)*cos(3*y)",
        "slide10_rational_baseline": {
            "n": 320,
            "free_dofs": 101761,
            "rational_stream_plus_check_seconds": 63.26,
            "reference_doc": "docs/CFAC_SPARSE_RESULTS.md",
        },
        "levels": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
