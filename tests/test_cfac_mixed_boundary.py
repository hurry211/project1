"""Unit and manufactured soundness tests for mixed Dirichlet/Neumann CFAC certificates."""

from fractions import Fraction as Q
from itertools import product

import pytest

from cfac.checker import check, edges
from cfac.mixed_checker import (
    SIDES,
    MixedProblem,
    check_mixed,
    integrate_poly_2d_triangle,
    mixed_constants,
    verify_mixed_l2,
)
from cfac.prototype import uniform_mesh
from cfac.spec import Problem
from research.cfac.mixed_study import (
    build_mixed_problem,
    exact_errors_sq,
    manufactured_catalog,
    reconstruct_equilibrated_rt0,
    solve_primal_p1,
)


def test_exact_rational_simplex_quadrature_matches_all_monomial_moments_up_to_degree_nine():
    from math import factorial

    ref_tri = ((Q(0), Q(0)), (Q(1), Q(0)), (Q(0), Q(1)))
    for deg in range(10):
        for a in range(deg + 1):
            b = deg - a
            got = integrate_poly_2d_triangle(((a, b, Q(1)),), ref_tri)
            want = Q(factorial(a) * factorial(b), factorial(a + b + 2))
            assert got == want


def test_all_dirichlet_matches_existing_unit_square_checker_identically():
    mesh = uniform_mesh(4)
    # Affine load f(x, y) = 1 + 2x - y/2
    c, a, b = Q(1), Q(2), Q(-1, 2)
    loads = []
    for tri in mesh.triangles:
        pts = [mesh.vertices[i] for i in tri]
        loads.append(sum(c + a * x + b * y for x, y in pts) / 3)

    orig_problem = Problem(mesh, loads, Q(3, 2), Q(1, 5), 3, (c, a, b))
    mixed_problem = MixedProblem(
        mesh=mesh,
        loads=loads,
        diffusion=Q(3, 2),
        epsilon=Q(1, 5),
        boundary_types={s: "dirichlet" for s in SIDES},
        neumann_data={},
        source_poly=((0, 0, c), (1, 0, a), (0, 1, b)),
    )
    primal = tuple(
        Q(0) if x in (0, 1) or y in (0, 1) else x * (1 - x) * y * (1 - y)
        for x, y in mesh.vertices
    )
    flux = tuple(Q(i - 5, 37) for i in range(len(edges(mesh))))

    c_orig = check(orig_problem, orig_problem.digest(), primal, flux)
    c_mixed_global = check_mixed(mixed_problem, mixed_problem.digest(), primal, flux, local_oscillation=False)
    c_mixed = check_mixed(mixed_problem, mixed_problem.digest(), primal, flux)

    assert c_orig.status == c_mixed_global.status == c_mixed.status == "CERTIFIED"
    assert c_mixed_global.cf_sq == Q(1, 18) and c_mixed_global.ct_sq == Q(0)
    assert c_mixed_global.gap_sq == c_orig.gap_sq
    assert c_mixed_global.volume_defect_sq == c_orig.defect_sq
    assert c_mixed_global.volume_oscillation_sq == c_orig.oscillation_sq
    assert c_mixed_global.neumann_defect_sq == Q(0)
    assert c_mixed_global.upper_sq == c_orig.upper_sq
    assert c_mixed.upper_sq <= c_orig.upper_sq


def test_mixed_constants_cover_all_fifteen_nonempty_partitions_and_reject_pure_neumann():
    seen_md = set()
    for bits in product(("dirichlet", "neumann"), repeat=4):
        btypes = dict(zip(SIDES, bits))
        if all(v == "neumann" for v in bits):
            with pytest.raises(ValueError, match="at least one Dirichlet side"):
                mixed_constants(btypes)
            continue
        cf_sq, ct_sq, m_d = mixed_constants(btypes)
        seen_md.add(m_d)
        assert cf_sq == Q(4, 9 * m_d)
        n_neu = sum(v == "neumann" for v in bits)
        if n_neu == 0:
            assert ct_sq == Q(0)
        elif n_neu == 3:
            assert ct_sq == Q(19, 9)
        else:
            assert ct_sq == Q(1)
    assert seen_md == {1, 2, 4, 5, 8}


def test_fail_closed_on_tampered_digest_bad_dirichlet_trace_and_load_mismatch():
    mesh = uniform_mesh(3)
    case = manufactured_catalog()[0]
    problem, _, _ = build_mixed_problem(mesh, case["diffusion"], Q(1, 10), case["u_poly"], case["boundary_types"])
    digest = problem.digest()
    zeros_v = (Q(0),) * len(mesh.vertices)
    zeros_q = (Q(0),) * len(edges(mesh))

    bad_digest = check_mixed(problem, "stale-digest", zeros_v, zeros_q)
    assert bad_digest.status == "ESTIMATED" and not bad_digest.accepted
    assert verify_mixed_l2(problem, "stale-digest", zeros_v, zeros_q, Q(1, 10)).status == "UNVERIFIED"

    # Corrupt a Dirichlet boundary vertex (0, 0)
    bad_primal = (Q(1, 100), *zeros_v[1:])
    bad_trace = check_mixed(problem, digest, bad_primal, zeros_q)
    assert bad_trace.status == "ESTIMATED" and "Dirichlet" in bad_trace.reason

    # Mismatched cell load vs source_poly
    tampered_loads = (problem.loads[0] + Q(1, 7), *problem.loads[1:])
    tampered_problem = MixedProblem(
        mesh=mesh,
        loads=tampered_loads,
        diffusion=problem.diffusion,
        epsilon=problem.epsilon,
        boundary_types=problem.boundary_types,
        neumann_data=problem.neumann_data,
        source_poly=problem.source_poly,
    )
    mismatch = check_mixed(tampered_problem, tampered_problem.digest(), zeros_v, zeros_q)
    assert mismatch.status == "ESTIMATED" and "average" in mismatch.reason

    with pytest.raises(ValueError, match="positive"):
        verify_mixed_l2(problem, digest, zeros_v, zeros_q, 0)


@pytest.mark.parametrize("case", manufactured_catalog(), ids=lambda c: c["id"])
def test_manufactured_mixed_bounds_hold_for_equilibrated_and_unequilibrated_fluxes(case):
    for n in (4, 8):
        mesh = uniform_mesh(n)
        problem, ux, uy = build_mixed_problem(
            mesh, case["diffusion"], Q(1, 10), case["u_poly"], case["boundary_types"]
        )
        digest = problem.digest()
        primal = solve_primal_p1(problem)
        true_e_sq, true_l2_sq = exact_errors_sq(problem, primal, case["u_poly"], ux, uy)

        # 1) Equilibrated RT0 flux
        flux = reconstruct_equilibrated_rt0(problem, primal)
        cert_e = check_mixed(problem, digest, primal, flux)
        cert_l2 = verify_mixed_l2(problem, digest, primal, flux, Q(1, 50))
        assert cert_e.status == "CERTIFIED" and cert_e.exact_volume_equilibrium
        assert cert_e.upper_sq >= true_e_sq
        assert cert_l2.upper_sq >= true_l2_sq

        # 2) Deliberately unequilibrated zero flux (nonzero volume AND Neumann boundary defects!)
        zero_flux = (Q(0),) * len(edges(mesh))
        cert_zero = check_mixed(problem, digest, primal, zero_flux)
        cert_zero_l2 = verify_mixed_l2(problem, digest, primal, zero_flux, Q(1, 50))
        assert cert_zero.status == "CERTIFIED"
        assert cert_zero.volume_defect_sq > 0 and cert_zero.neumann_defect_sq > 0
        assert cert_zero.upper_sq >= true_e_sq
        assert cert_zero_l2.upper_sq >= true_l2_sq
