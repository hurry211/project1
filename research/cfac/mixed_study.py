"""Validate mixed-BC CFAC energy and L2 upper bounds on four analytic manufactured problems."""

import argparse
from collections import defaultdict, deque
from fractions import Fraction as Q
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import lsqr, spsolve

from cfac.checker import _geometry, _grad, edges
from cfac.mixed_checker import (
    OUTWARD_NORMAL,
    SIDES,
    MixedProblem,
    _classify_boundary,
    add_poly_2d,
    check_mixed,
    eval_poly_2d,
    integrate_poly_1d_interval,
    integrate_poly_2d_triangle,
    mul_poly_2d,
    normalize_polynomial_1d,
    normalize_polynomial_2d,
    verify_mixed_l2,
)
from cfac.prototype import uniform_mesh


def diff_poly_2d(poly, axis):
    out = []
    for ix, iy, c in poly:
        if axis == 0 and ix > 0:
            out.append((ix - 1, iy, c * ix))
        elif axis == 1 and iy > 0:
            out.append((ix, iy - 1, c * iy))
    return normalize_polynomial_2d(out)


def trace_poly_1d(poly_2d, side):
    """Restrict P(x, y) to a side of (0,1)^2 as a 1D polynomial in s in [0, 1]."""
    acc = defaultdict(Q)
    for ix, iy, c in poly_2d:
        if side == "bottom":  # y = 0, s = x
            if iy == 0:
                acc[ix] += c
        elif side == "top":  # y = 1, s = x
            acc[ix] += c
        elif side == "left":  # x = 0, s = y
            if ix == 0:
                acc[iy] += c
        elif side == "right":  # x = 1, s = y
            acc[iy] += c
    max_deg = max(acc, default=0)
    return normalize_polynomial_1d([acc[k] for k in range(max_deg + 1)])


def manufactured_catalog():
    """Four smooth polynomial manufactured solutions covering all four mixed-BC classes."""
    # M1: 3 Dirichlet + 1 Neumann (right), m_D = 5
    # u1(x,y) = x * (2 - 3/4 x^2) * y * (1 - y) = (2x - 3/4 x^3)(y - y^2)
    u1 = mul_poly_2d(((1, 0, Q(2)), (3, 0, Q(-3, 4))), ((0, 1, Q(1)), (0, 2, Q(-1))))

    # M2: 2 Adjacent Dirichlet (bottom, left) + 2 Adjacent Neumann (right, top), m_D = 2
    # u2(x,y) = x*y*(1 - 1/2 x^2)*(1 + 1/3 y) + 1/5 x^2 y^2
    u2 = add_poly_2d(
        mul_poly_2d(((1, 0, Q(1)), (3, 0, Q(-1, 2))), ((0, 1, Q(1)), (0, 2, Q(1, 3)))),
        ((2, 2, Q(1, 5)),),
    )

    # M3: 1 Dirichlet (left) + 3 Neumann (bottom, right, top), m_D = 1
    # u3(x,y) = x*(1 - 1/3 x)*(1/2 + y - 2/3 y^3)
    u3 = mul_poly_2d(
        ((1, 0, Q(1)), (2, 0, Q(-1, 3))),
        ((0, 0, Q(1, 2)), (0, 1, Q(1)), (0, 3, Q(-2, 3))),
    )

    # M4: 2 Opposite Dirichlet (left, right) + 2 Opposite Neumann (bottom, top), m_D = 4
    # u4(x,y) = x*(1 - x)*(1 + 1/2 x)*(1/2 + 1/3 y^2 - 1/5 y^3)
    u4 = mul_poly_2d(
        mul_poly_2d(((1, 0, Q(1)), (2, 0, Q(-1))), ((0, 0, Q(1)), (1, 0, Q(1, 2)))),
        ((0, 0, Q(1, 2)), (0, 2, Q(1, 3)), (0, 3, Q(-1, 5))),
    )

    return [
        {
            "id": "M1_3D_1N",
            "title": "Three Dirichlet sides + right Neumann (m_D=5)",
            "diffusion": Q(3, 2),
            "u_poly": u1,
            "boundary_types": {"bottom": "dirichlet", "right": "neumann",
                               "top": "dirichlet", "left": "dirichlet"},
        },
        {
            "id": "M2_2adjD_2adjN",
            "title": "Adjacent Dirichlet (bottom, left) + adjacent Neumann (right, top) (m_D=2)",
            "diffusion": Q(2, 1),
            "u_poly": u2,
            "boundary_types": {"bottom": "dirichlet", "right": "neumann",
                               "top": "neumann", "left": "dirichlet"},
        },
        {
            "id": "M3_1D_3N",
            "title": "Single Dirichlet side (left) + three Neumann sides (m_D=1)",
            "diffusion": Q(5, 4),
            "u_poly": u3,
            "boundary_types": {"bottom": "neumann", "right": "neumann",
                               "top": "neumann", "left": "dirichlet"},
        },
        {
            "id": "M4_2oppD_2oppN",
            "title": "Opposite Dirichlet (left, right) + opposite Neumann (bottom, top) (m_D=4)",
            "diffusion": Q(1, 1),
            "u_poly": u4,
            "boundary_types": {"bottom": "neumann", "right": "dirichlet",
                               "top": "neumann", "left": "dirichlet"},
        },
    ]


def build_mixed_problem(mesh, diffusion, epsilon, u_poly, boundary_types):
    ux = diff_poly_2d(u_poly, 0)
    uy = diff_poly_2d(u_poly, 1)
    uxx = diff_poly_2d(ux, 0)
    uyy = diff_poly_2d(uy, 1)
    lap = add_poly_2d(uxx, uyy)
    f_poly = normalize_polynomial_2d([(ix, iy, -diffusion * c) for ix, iy, c in lap])

    # Verify u vanishes identically on all declared Dirichlet sides
    for side, kind in boundary_types.items():
        if kind == "dirichlet":
            assert trace_poly_1d(u_poly, side) == (Q(0),), f"u nonzero on Dirichlet side {side}"

    neumann_data = {}
    for side, kind in boundary_types.items():
        if kind == "neumann":
            nx, ny = OUTWARD_NORMAL[side]
            grad_dot_n = add_poly_2d(
                [(ix, iy, diffusion * nx * c) for ix, iy, c in ux],
                [(ix, iy, diffusion * ny * c) for ix, iy, c in uy],
            )
            neumann_data[side] = trace_poly_1d(grad_dot_n, side)

    cells, _, _ = _geometry(mesh)
    loads = tuple(
        integrate_poly_2d_triangle(f_poly, cell.points) / (cell.twice_area / 2)
        for cell in cells
    )
    return MixedProblem(
        mesh=mesh,
        loads=loads,
        diffusion=diffusion,
        epsilon=epsilon,
        boundary_types=boundary_types,
        neumann_data=neumann_data,
        source_poly=f_poly,
    ), ux, uy


def solve_primal_p1(problem):
    """Solve the P1 Galerkin problem and quantize interior/Neumann DOFs to exact rationals."""
    cells, _, _ = _geometry(problem.mesh)
    dirichlet_vertices, boundary_edges = _classify_boundary(
        problem.mesh, cells, problem.boundary_types
    )
    n_verts = len(problem.mesh.vertices)
    edge_list = edges(problem.mesh)
    k_val = float(problem.diffusion)

    K = lil_matrix((n_verts, n_verts), dtype=float)
    rhs = np.zeros(n_verts, dtype=float)

    for cid, cell in enumerate(cells):
        area = float(cell.twice_area) / 2.0
        grads = [(float(gx), float(gy)) for gx, gy in cell.grads]
        for a_idx, va in enumerate(cell.tri):
            # Exact integral of source_poly * lambda_a on cell
            p0, p1, p2 = cell.points
            # lambda_a(x,y) = 1 at cell.points[a_idx], affine with gradient cell.grads[a_idx]
            gx_a, gy_a = cell.grads[a_idx]
            c0_a = Q(1) - gx_a * cell.points[a_idx][0] - gy_a * cell.points[a_idx][1]
            lam_poly = normalize_polynomial_2d(((0, 0, c0_a), (1, 0, gx_a), (0, 1, gy_a)))
            if problem.source_poly is not None:
                load_int = integrate_poly_2d_triangle(mul_poly_2d(problem.source_poly, lam_poly), cell.points)
            else:
                load_int = (cell.twice_area / 2) * problem.loads[cid] / 3
            rhs[va] += float(load_int)
            for b_idx, vb in enumerate(cell.tri):
                K[va, vb] += k_val * area * (grads[a_idx][0] * grads[b_idx][0] + grads[a_idx][1] * grads[b_idx][1])

    for eid, (side, _, s0, s1, _) in boundary_edges.items():
        if problem.boundary_types[side] != "neumann":
            continue
        i, j = edge_list[eid]
        pi_pt, pj_pt = problem.mesh.vertices[i], problem.mesh.vertices[j]
        axis = 0 if side in ("left", "right") else 1
        si, sj = pi_pt[1 - axis], pj_pt[1 - axis]
        length = s1 - s0
        g_coefs = problem.neumann_data[side]
        # phi_i(s) = (sj - s) / (sj - si), phi_j(s) = (s - si) / (sj - si)
        denom = sj - si
        # Product g(s) * (a0 + a1 * s)
        for v_idx, a0, a1 in ((i, sj / denom, Q(-1) / denom), (j, -si / denom, Q(1) / denom)):
            prod = [Q(0)] * (len(g_coefs) + 1)
            for deg, gc in enumerate(g_coefs):
                prod[deg] += gc * a0
                prod[deg + 1] += gc * a1
            rhs[v_idx] += float(integrate_poly_1d_interval(prod, s0, s1))

    free = [idx for idx in range(n_verts) if idx not in dirichlet_vertices]
    K_csr = K.tocsr()
    u_free = spsolve(K_csr[free][:, free], rhs[free])
    primal = [Q(0)] * n_verts
    for idx, val in zip(free, u_free):
        primal[idx] = Q(float(val))
    return tuple(primal)


def reconstruct_equilibrated_rt0(problem, primal):
    """Reconstruct an RT0 flux close to a*grad(v_h) with EXACT rational volume & Neumann mean equilibrium."""
    cells, _, _ = _geometry(problem.mesh)
    _, boundary_edges = _classify_boundary(problem.mesh, cells, problem.boundary_types)
    n_edges = len(edges(problem.mesh))
    n_cells = len(cells)
    k_val = float(problem.diffusion)

    # Prescribe exact rational moments on Neumann boundary edges: sign * F_e = int_e g_N ds.
    prescribed = {}
    dirichlet_eids = set()
    for eid, (side, outward_sign, s0, s1, _) in boundary_edges.items():
        if problem.boundary_types[side] == "neumann":
            g_int = integrate_poly_1d_interval(problem.neumann_data[side], s0, s1)
            prescribed[eid] = outward_sign * g_int
        else:
            dirichlet_eids.add(eid)

    # First obtain a smooth least-squares / KKT float estimate minimizing ||q - k grad v||^2
    # subject to cell divergence constraints.
    free_edges = [e for e in range(n_edges) if e not in prescribed]
    free_index = {e: idx for idx, e in enumerate(free_edges)}

    # Build divergence constraint B * F_free = target_div and least-squares target on 3 midpoints/cell
    rows_A, cols_A, vals_A, rhs_A = [], [], [], []
    row_counter = 0
    weight_eq = 1e4  # High weight for soft guidance; exact spanning tree enforces 0 defect afterward!
    for cid, cell in enumerate(cells):
        area = float(cell.twice_area) / 2.0
        target_sum = -float((cell.twice_area / 2) * problem.loads[cid])
        rem = target_sum
        for sign, eid in zip(cell.signs, cell.edge_ids):
            if eid in prescribed:
                rem -= sign * float(prescribed[eid])
            else:
                rows_A.append(row_counter)
                cols_A.append(free_index[eid])
                vals_A.append(weight_eq * sign)
        rhs_A.append(weight_eq * rem)
        row_counter += 1

        grads = [float(g) for g in _grad(cell, primal)]
        t_area = float(cell.twice_area)
        w_gap = math.sqrt(area / (3.0 * k_val))
        pts = [(float(px), float(py)) for px, py in cell.points]
        for i, j in ((1, 2), (2, 0), (0, 1)):
            mx = 0.5 * (pts[i][0] + pts[j][0])
            my = 0.5 * (pts[i][1] + pts[j][1])
            for d, coord in ((0, mx), (1, my)):
                target_q = k_val * grads[d]
                for local_l, (sign, eid) in enumerate(zip(cell.signs, cell.edge_ids)):
                    coeff = sign * (coord - pts[local_l][d]) / t_area
                    if eid in prescribed:
                        target_q -= coeff * float(prescribed[eid])
                    else:
                        rows_A.append(row_counter)
                        cols_A.append(free_index[eid])
                        vals_A.append(w_gap * coeff)
                rhs_A.append(w_gap * target_q)
                row_counter += 1

    from scipy.sparse import coo_matrix
    A_mat = coo_matrix((vals_A, (rows_A, cols_A)), shape=(row_counter, len(free_edges))).tocsr()
    est_free = lsqr(A_mat, np.array(rhs_A, dtype=float), atol=1e-13, btol=1e-13, iter_lim=4000)[0]

    flux = [Q(0)] * n_edges
    for eid, val in prescribed.items():
        flux[eid] = val
    for eid, val in zip(free_edges, est_free):
        flux[eid] = Q(float(val))

    # Exact rational spanning-tree projection rooted at the outside via Dirichlet edges!
    # Node -1 is the exterior Dirichlet reservoir; nodes 0..n_cells-1 are triangles.
    adj = defaultdict(list)
    for cid, cell in enumerate(cells):
        for sign, eid in zip(cell.signs, cell.edge_ids):
            if eid in prescribed:
                continue
            if eid in dirichlet_eids:
                adj[-1].append((cid, eid, sign))
                adj[cid].append((-1, eid, sign))
            else:
                # Find sharing cell later
                pass

    edge_cells = defaultdict(list)
    for cid, cell in enumerate(cells):
        for sign, eid in zip(cell.signs, cell.edge_ids):
            if eid not in prescribed and eid not in dirichlet_eids:
                edge_cells[eid].append((cid, sign))
    for eid, pair in edge_cells.items():
        (c1, s1), (c2, s2) = pair
        adj[c1].append((c2, eid, s1))
        adj[c2].append((c1, eid, s2))

    visited = {-1}
    parent = {}
    order = []
    queue = deque([-1])
    while queue:
        u = queue.popleft()
        for v, eid, sign_at_v_or_u in adj[u]:
            if v not in visited:
                visited.add(v)
                # Find the sign of eid in cell v
                v_cell = cells[v]
                v_sign = v_cell.signs[v_cell.edge_ids.index(eid)]
                parent[v] = (u, eid, v_sign)
                order.append(v)
                queue.append(v)
    assert len(visited) == n_cells + 1, "mesh not connected to Dirichlet boundary"

    # Post-order leaf-to-root exact rational adjustment of tree edges!
    for cid in reversed(order):
        cell = cells[cid]
        _, tree_eid, tree_sign = parent[cid]
        target_outward_sum = -(cell.twice_area / 2) * problem.loads[cid]
        other_sum = sum(
            sign * flux[eid]
            for sign, eid in zip(cell.signs, cell.edge_ids)
            if eid != tree_eid
        )
        # We need other_sum + tree_sign * flux[tree_eid] == target_outward_sum
        flux[tree_eid] = tree_sign * (target_outward_sum - other_sum)

    # Optimize in the exact divergence-free curl space delta_F_(i<j) = psi_j - psi_i,
    # where psi is constant on each connected component of Gamma_N (so delta_F == 0 on Gamma_N
    # and sum_{dK} s_{K,e} delta_F_e == 0 identically in exact Fraction arithmetic!).
    edge_list = edges(problem.mesh)
    n_verts = len(problem.mesh.vertices)
    parent_uf = list(range(n_verts))

    def find_uf(x):
        while parent_uf[x] != x:
            parent_uf[x] = parent_uf[parent_uf[x]]
            x = parent_uf[x]
        return x

    def union_uf(a, b):
        ra, rb = find_uf(a), find_uf(b)
        if ra != rb:
            parent_uf[rb] = ra

    neumann_verts = set()
    for eid in prescribed:
        vi, vj = edge_list[eid]
        neumann_verts.update((vi, vj))
        union_uf(vi, vj)

    # Map each vertex (or merged Gamma_N component) to a condensed stream-function DOF;
    # pin one anchor component/vertex to remove the global constant nullspace.
    rep_to_dof = {}
    anchor_rep = find_uf(next(iter(neumann_verts))) if neumann_verts else 0
    for v in range(n_verts):
        rep = find_uf(v)
        if rep == anchor_rep:
            continue
        if rep not in rep_to_dof:
            rep_to_dof[rep] = len(rep_to_dof)

    n_psi = len(rep_to_dof)
    if n_psi > 0:
        H = lil_matrix((n_psi, n_psi), dtype=float)
        g_rhs = np.zeros(n_psi, dtype=float)
        for cell in cells:
            area = float(cell.twice_area) / 2.0
            t_area = float(cell.twice_area)
            grads = [float(g) for g in _grad(cell, primal)]
            pts = [(float(px), float(py)) for px, py in cell.points]
            out0 = [float(sign * flux[eid]) for sign, eid in zip(cell.signs, cell.edge_ids)]
            # For each local edge l, sign_l * delta_F_{eid_l} = sign_l * (psi_{j_l} - psi_{i_l})
            local_dofs = []
            for sign, eid in zip(cell.signs, cell.edge_ids):
                vi, vj = edge_list[eid]
                di = rep_to_dof.get(find_uf(vi))
                dj = rep_to_dof.get(find_uf(vj))
                entries = []
                if dj is not None:
                    entries.append((dj, float(sign)))
                if di is not None:
                    entries.append((di, -float(sign)))
                local_dofs.append(entries)

            weight = area / (3.0 * k_val)
            for i, j in ((1, 2), (2, 0), (0, 1)):
                coords = (0.5 * (pts[i][0] + pts[j][0]), 0.5 * (pts[i][1] + pts[j][1]))
                for d in (0, 1):
                    r0 = sum(F * (coords[d] - pt[d]) for F, pt in zip(out0, pts)) / t_area - k_val * grads[d]
                    row_terms = defaultdict(float)
                    for l_idx, entries in enumerate(local_dofs):
                        factor = (coords[d] - pts[l_idx][d]) / t_area
                        for dof, sgn in entries:
                            row_terms[dof] += sgn * factor
                    for d1, c1 in row_terms.items():
                        g_rhs[d1] -= weight * c1 * r0
                        for d2, c2 in row_terms.items():
                            H[d1, d2] += weight * c1 * c2

        psi_sol = spsolve(H.tocsr(), g_rhs)
        psi_vert = [Q(0)] * n_verts
        for v in range(n_verts):
            dof = rep_to_dof.get(find_uf(v))
            if dof is not None:
                psi_vert[v] = Q(float(psi_sol[dof]))
        for eid, (vi, vj) in enumerate(edge_list):
            flux[eid] += psi_vert[vj] - psi_vert[vi]

    return tuple(flux)


def exact_errors_sq(problem, primal, u_poly, ux_poly, uy_poly):
    """Exact rational ||u - v_h||_a^2 and ||u - v_h||_{L2(Omega)}^2 over all triangles."""
    cells, _, _ = _geometry(problem.mesh)
    k = problem.diffusion
    energy_sq = Q()
    l2_sq = Q()
    for cell in cells:
        gx_v, gy_v = _grad(cell, primal)
        # On cell, v_h(x,y) = v0 + gx_v*(x - x0) + gy_v*(y - y0)
        x0, y0 = cell.points[0]
        v0 = primal[cell.tri[0]]
        c0 = v0 - gx_v * x0 - gy_v * y0
        v_poly = normalize_polynomial_2d(((0, 0, c0), (1, 0, gx_v), (0, 1, gy_v)))

        err_u = add_poly_2d(u_poly, v_poly, scale_q=Q(-1))
        err_ux = add_poly_2d(ux_poly, ((0, 0, gx_v),), scale_q=Q(-1))
        err_uy = add_poly_2d(uy_poly, ((0, 0, gy_v),), scale_q=Q(-1))

        grad_err_sq = add_poly_2d(mul_poly_2d(err_ux, err_ux), mul_poly_2d(err_uy, err_uy))
        energy_sq += k * integrate_poly_2d_triangle(grad_err_sq, cell.points)
        l2_sq += integrate_poly_2d_triangle(mul_poly_2d(err_u, err_u), cell.points)
    return energy_sq, l2_sq


def run_study(levels=(4, 8, 16, 32)):
    records = []
    for case in manufactured_catalog():
        for n in levels:
            mesh = uniform_mesh(n)
            problem, ux, uy = build_mixed_problem(
                mesh=mesh,
                diffusion=case["diffusion"],
                epsilon=Q(1, 20),
                u_poly=case["u_poly"],
                boundary_types=case["boundary_types"],
            )
            trusted = problem.digest()
            primal = solve_primal_p1(problem)
            flux = reconstruct_equilibrated_rt0(problem, primal)

            cert_e = check_mixed(problem, trusted, primal, flux)
            cert_l2 = verify_mixed_l2(problem, trusted, primal, flux, Q(1, 100))
            true_e_sq, true_l2_sq = exact_errors_sq(problem, primal, case["u_poly"], ux, uy)

            assert cert_e.status == "CERTIFIED" and cert_e.exact_volume_equilibrium
            assert cert_e.upper_sq >= true_e_sq, f"Energy upper bound violated on {case['id']} n={n}"
            assert cert_l2.upper_sq >= true_l2_sq, f"L2 upper bound violated on {case['id']} n={n}"

            true_e = math.sqrt(float(true_e_sq))
            bound_e = math.sqrt(float(cert_e.upper_sq))
            true_l2 = math.sqrt(float(true_l2_sq))
            bound_l2 = math.sqrt(float(cert_l2.upper_sq))

            records.append({
                "case": case["id"],
                "title": case["title"],
                "n": n,
                "triangles": len(mesh.triangles),
                "vertices": len(mesh.vertices),
                "cf_sq": str(cert_e.cf_sq),
                "ct_sq": str(cert_e.ct_sq),
                "exact_volume_equilibrium": cert_e.exact_volume_equilibrium,
                "true_energy_error": true_e,
                "certified_energy_upper": bound_e,
                "energy_effectivity": bound_e / true_e,
                "energy_bound_valid": cert_e.upper_sq >= true_e_sq,
                "true_l2_error": true_l2,
                "certified_l2_upper": bound_l2,
                "l2_effectivity": bound_l2 / true_l2,
                "l2_bound_valid": cert_l2.upper_sq >= true_l2_sq,
                "l2_verdict_at_0_01": cert_l2.status,
            })
    return records


def write_evidence(output_dir: Path, levels=(4, 8, 16, 32)):
    output_dir.mkdir(parents=True, exist_ok=True)
    records = run_study(levels=levels)
    summary = {
        "cases": len(manufactured_catalog()),
        "levels": list(levels),
        "total_runs": len(records),
        "all_energy_bounds_valid": all(r["energy_bound_valid"] for r in records),
        "all_l2_bounds_valid": all(r["l2_bound_valid"] for r in records),
        "finest_energy_effectivity_range": [
            min(r["energy_effectivity"] for r in records if r["n"] == levels[-1]),
            max(r["energy_effectivity"] for r in records if r["n"] == levels[-1]),
        ],
        "records": records,
    }
    (output_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# E4 — Mixed Dirichlet/Neumann CFAC Error Upper Bounds",
        "",
        "Exact rational Prager–Synge energy and Friedrichs-derived $L^2$ upper bounds on $(0,1)^2$ across all four mixed-BC regimes (`3D+1N`, `2-adj-D+2-adj-N`, `1D+3N`, `2-opp-D+2-opp-N`).",
        "Equilibrated RT0 fluxes use exact rational spanning-tree projection rooted at $\\Gamma_D$ (`volume_defect_sq = 0`).",
        "",
        "| Case | $n$ | $C_F^2$ | $C_T^2$ | True $\\|u-v_h\\|_a$ | Certified $U_E$ | $U_E / E_{\\text{true}}$ | True $\\|u-v_h\\|_{L^2}$ | Certified $U_{L^2}$ | $U_{L^2} / e_{L^2}$ | $L^2 \\le 0.01$ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in records:
        lines.append(
            f"| `{r['case']}` | {r['n']} | `{r['cf_sq']}` | `{r['ct_sq']}` | "
            f"{r['true_energy_error']:.5e} | {r['certified_energy_upper']:.5e} | {r['energy_effectivity']:.3f} | "
            f"{r['true_l2_error']:.5e} | {r['certified_l2_upper']:.5e} | {r['l2_effectivity']:.2f} | {r['l2_verdict_at_0_01']} |"
        )
    lines.extend([
        "",
        f"- All {len(records)} energy bounds satisfy $U_E^2 \\ge \\|u - v_h\\|_a^2$ in exact rational arithmetic: `{summary['all_energy_bounds_valid']}`.",
        f"- All {len(records)} $L^2$ bounds satisfy $U_{{L^2}}^2 \\ge \\|u - v_h\\|_{{L^2}}^2$ in exact rational arithmetic: `{summary['all_l2_bounds_valid']}`.",
        "- Scope and `UNPROVEN` extensions are documented in `docs/CFAC_MIXED_BOUNDARY_DRAFT.md`.",
    ])
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = write_evidence(args.output)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
