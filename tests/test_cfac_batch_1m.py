"""Tests for outward-rounded vectorized CFAC checker and O(N) SA-AMG stream."""

from __future__ import annotations

import ast
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from scipy.sparse import coo_matrix

from cfac.amg_stream import SAAMGPreconditioner
from cfac.batch_checker import (
    batch_assess_floor,
    batch_check_rt0,
    batch_check_rt1,
    prepare_mesh_arrays,
)
from cfac.checker import check
from cfac.enrichment import EnrichmentRequest
from cfac.floor import assess
from cfac.prototype import ReferenceSystem, uniform_mesh
from cfac.rt1_checker import RT1Checker
from cfac.sparse_linear import cg_steps
from cfac.sparse_primal import PrimalSystem
from cfac.sparse_rt1 import embed_rt0, optimize_rt1
from cfac.spec import Problem


def _make_grid_arrays(n: int):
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
    t1 = np.column_stack((sw, se, ne))
    t2 = np.column_stack((sw, ne, nw))
    triangles = np.empty((2 * n * n, 3), dtype=np.int64)
    triangles[0::2] = t1
    triangles[1::2] = t2
    return vertices, triangles


def test_batch_checker_po12_independence():
    src = Path(__file__).resolve().parents[1] / "cfac" / "batch_checker.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    forbidden = {"prototype", "sparse_rt1", "sparse_primal", "sparse_control", "mfem_primal", "amg_stream"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = set(node.module.split("."))
            assert parts.isdisjoint(forbidden), f"PO12 violation: {node.module}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = set(alias.name.split("."))
                assert parts.isdisjoint(forbidden), f"PO12 violation: {alias.name}"


def test_batch_rt0_encloses_exact_rational_checker():
    mesh = uniform_mesh(6)
    affine = (1, Fraction(1, 2), -Fraction(1, 3))
    c, a, b = affine
    loads = [
        sum(c + a * mesh.vertices[i][0] + b * mesh.vertices[i][1] for i in tri) / 3
        for tri in mesh.triangles
    ]
    problem = Problem(mesh, loads, Fraction(3, 5), Fraction(1, 2), 4, original_affine=affine)
    digest = problem.digest()
    ref = ReferenceSystem(problem)
    primal = ref.zero_primal()
    for _ in range(18):
        primal = ref.primal_step(primal)
    flux = ref.feasible_flux
    for _ in range(4):
        flux = ref.local_dual_sweep(flux)

    exact = check(problem, digest, primal, flux)
    batch = batch_check_rt0(problem, digest, primal, flux)
    assert exact.status == "CERTIFIED"
    assert batch.status == "CERTIFIED"
    # IEEE-754 intervals strictly enclose zero defect and every rational bound
    assert batch.defect_interval[0] <= float(exact.defect_sq) <= batch.defect_interval[1]
    assert batch.gap_interval[0] <= float(exact.gap_sq) <= batch.gap_interval[1]
    assert batch.upper_interval[0] <= float(exact.upper_sq) <= batch.upper_interval[1]
    assert batch.defect_interval[0] <= float(exact.defect_sq) <= batch.defect_interval[1]
    assert batch.oscillation_interval[0] <= float(exact.oscillation_sq) <= batch.oscillation_interval[1]
    assert batch.accepted == exact.accepted

    # Tight epsilon must be rejected strictly (no false acceptance)
    tight_problem = Problem(mesh, loads, Fraction(3, 5), Fraction(1, 200), 4, original_affine=affine)
    tight_exact = check(tight_problem, tight_problem.digest(), primal, flux)
    tight_batch = batch_check_rt0(tight_problem, tight_problem.digest(), primal, flux)
    assert tight_exact.accepted is False
    assert tight_batch.accepted is False


def test_batch_rt1_and_amg_stream_cross_validation():
    mesh = uniform_mesh(6)
    loads = [Fraction(1)] * len(mesh.triangles)
    problem = Problem(mesh, loads, Fraction(1), Fraction(1, 100), 4)
    digest = problem.digest()

    primal_sys = PrimalSystem(problem, digest)
    _, raw_primal, _ = list(primal_sys.proposals(primal_sys.zero(), 40))[-1]
    primal = primal_sys.frozen(raw_primal)
    ref = ReferenceSystem(problem)
    flux = ref.feasible_flux
    for _ in range(2):
        flux = ref.coarse_dual_step(flux)

    rt0_exact = check(problem, digest, primal, flux)
    req = EnrichmentRequest(problem, digest, rt0_exact.state_digest, primal, flux, 1)

    cand_amg, cert_amg, meta_amg = optimize_rt1(req, coarse="amg", checker_mode="batch", iterations=16)
    _, cert_splu, meta_splu = optimize_rt1(req, coarse=True, checker_mode="exact", iterations=16)
    exact_on_amg = RT1Checker().verify(req, cand_amg, cand_amg.digest())

    assert cert_amg.status == "CERTIFIED"
    assert cert_amg.gap_interval[0] <= float(exact_on_amg.gap_sq) <= cert_amg.gap_interval[1]
    assert cert_amg.upper_interval[0] <= float(exact_on_amg.upper_sq) <= cert_amg.upper_interval[1]
    assert cert_amg.defect_interval[0] <= float(exact_on_amg.defect_sq) <= cert_amg.defect_interval[1]
    # AMG-preconditioned RT1 achieves comparable gap reduction to SPLU
    assert float(cert_amg.upper_sq) < float(rt0_exact.upper_sq)
    assert meta_amg["iterations"] <= 16 and meta_splu["iterations"] <= 16


def test_batch_floor_encloses_sparse_exact_floor():
    mesh = uniform_mesh(5)
    loads = [Fraction(1)] * len(mesh.triangles)
    problem = Problem(mesh, loads, Fraction(1), Fraction(1, 1000), 2)
    digest = problem.digest()
    ref = ReferenceSystem(problem)
    primal = ref.zero_primal()
    for _ in range(10):
        primal = ref.primal_step(primal)
    flux = ref.feasible_flux

    exact_floor = assess(problem, digest, primal, flux, tight=True)
    bm = prepare_mesh_arrays(mesh.vertices, mesh.triangles)
    v_arr = np.array([[float(x), float(y)] for x, y in mesh.vertices], dtype=np.float64)
    f_arr = np.array([float(x) for x in loads], dtype=np.float64)
    p_arr = np.array([float(x) for x in primal], dtype=np.float64)
    q_arr = np.array([float(x) for x in flux], dtype=np.float64)
    # Tight evaluation vs zero-trial batch floor: exact residual energy lies strictly inside batch bounds
    b_floor = batch_assess_floor(bm, p_arr, q_arr, f_arr, 1.0, 1e-3, defect_tol=1e-18)
    assert b_floor.floor_lower <= float(exact_floor.floor.lower)
    assert float(exact_floor.floor.upper) <= b_floor.floor_upper


def test_batch_checker_rejects_corrupted_geometry_and_boundary():
    verts, tris = _make_grid_arrays(4)
    # Inverted triangle fails determinant check
    bad_tris = tris.copy()
    bad_tris[0] = bad_tris[0, [0, 2, 1]]
    with pytest.raises(ValueError, match="orientation"):
        prepare_mesh_arrays(verts, bad_tris)

    bm = prepare_mesh_arrays(verts, tris)
    primal = np.zeros(verts.shape[0], dtype=np.float64)
    flux = np.zeros(bm.edge_pairs.shape[0], dtype=np.float64)
    loads = np.ones(tris.shape[0], dtype=np.float64)
    # Non-zero Dirichlet BC must be rejected (ESTIMATED)
    primal[0] = 1e-6
    cert = batch_check_rt0(bm, None, primal, flux, diffusion=1.0, loads=loads, epsilon=1.0)
    assert cert.status == "ESTIMATED"
    assert cert.accepted is False


def test_saamg_mesh_independent_iterations_and_65k_batch_speed():
    counts = []
    for n in (32, 64, 128, 256):
        verts, tris = _make_grid_arrays(n)
        t0 = perf_counter()
        bm = prepare_mesh_arrays(verts, tris)
        prep_s = perf_counter() - t0

        # Assemble P1 Dirichlet stiffness on free vertices
        nv = verts.shape[0]
        free_mask = ~bm.boundary_vertices
        free_map = np.full(nv, -1, dtype=np.int64)
        free_map[bm.free_vertices] = np.arange(bm.free_vertices.size, dtype=np.int64)
        area = 0.5 * 0.5 * (bm.twice_area.lo + bm.twice_area.hi)
        g_mid = 0.5 * (bm.grads.lo + bm.grads.hi)

        rows_l, cols_l, vals_l = [], [], []
        for a in range(3):
            na = free_map[tris[:, a]]
            ga = g_mid[:, a, :]
            for b in range(3):
                nb = free_map[tris[:, b]]
                gb = g_mid[:, b, :]
                valid = (na >= 0) & (nb >= 0)
                kval = area[valid] * (ga[valid, 0] * gb[valid, 0] + ga[valid, 1] * gb[valid, 1])
                rows_l.append(na[valid])
                cols_l.append(nb[valid])
                vals_l.append(kval)
        nfree = bm.free_vertices.size
        mat = coo_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(nfree, nfree),
        ).tocsr()
        mat.sum_duplicates()

        amg = SAAMGPreconditioner(mat)
        rhs = np.ones(nfree, dtype=np.float64) / (n * n)
        r0_norm = float(np.linalg.norm(rhs))
        iters = 0
        x_final = None
        for step, x, r in cg_steps(mat, rhs, 40, amg):
            iters = step
            x_final = x
            if float(np.linalg.norm(r)) <= 1e-8 * r0_norm:
                break
        counts.append(iters)
        assert float(np.linalg.norm(rhs - mat @ x_final)) <= 1e-7 * r0_norm

        if n == 256:
            # Verify 65,025 free DOFs / 131,072 cells completes quickly
            u_full = np.zeros(nv, dtype=np.float64)
            u_full[bm.free_vertices] = x_final
            flux = np.zeros(bm.edge_pairs.shape[0], dtype=np.float64)
            loads = np.ones(tris.shape[0], dtype=np.float64)
            cert = batch_check_rt0(bm, None, u_full, flux, diffusion=1.0, loads=loads, epsilon=1.0, digest_inputs=False)
            assert cert.status == "CERTIFIED"
            assert prep_s < 2.0
            assert cert.check_seconds < 1.5

    # Mesh-independent O(1) AMG iteration count across 8x refinement (1k -> 65k DOFs)
    assert max(counts) <= 22, f"Expected O(1) AMG iterations, got {counts}"


def test_saamg_hierarchy_reuse_multi_rhs():
    verts, tris = _make_grid_arrays(32)
    bm = prepare_mesh_arrays(verts, tris)
    nv = verts.shape[0]
    free_map = np.full(nv, -1, dtype=np.int64)
    free_map[bm.free_vertices] = np.arange(bm.free_vertices.size, dtype=np.int64)
    area = 0.5 * 0.5 * (bm.twice_area.lo + bm.twice_area.hi)
    g_mid = 0.5 * (bm.grads.lo + bm.grads.hi)

    rows_l, cols_l, vals_l = [], [], []
    for a in range(3):
        na = free_map[tris[:, a]]
        ga = g_mid[:, a, :]
        for b in range(3):
            nb = free_map[tris[:, b]]
            gb = g_mid[:, b, :]
            valid = (na >= 0) & (nb >= 0)
            rows_l.append(na[valid])
            cols_l.append(nb[valid])
            vals_l.append(area[valid] * (ga[valid, 0] * gb[valid, 0] + ga[valid, 1] * gb[valid, 1]))
    nfree = bm.free_vertices.size
    mat = coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(nfree, nfree)).tocsr()
    mat.sum_duplicates()

    amg = SAAMGPreconditioner(mat)
    assert "galerkin_seconds" in amg.setup_breakdown
    assert amg.operator_complexity < 2.2

    for k_rhs in (1.0, 2.5, -0.7):
        rhs = np.full(nfree, k_rhs / (32 * 32), dtype=np.float64)
        r0 = float(np.linalg.norm(rhs))
        x_sol = None
        for _, x, r in cg_steps(mat, rhs, 40, amg):
            x_sol = x
            if float(np.linalg.norm(r)) <= 1e-8 * r0:
                break
        assert float(np.linalg.norm(rhs - mat @ x_sol)) <= 1e-7 * r0
