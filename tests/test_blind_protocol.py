"""Unit tests for the zero-leakage split-role blind challenge protocol."""

from pathlib import Path
import json

import pytest

from sciagent.blind_protocol import (
    certify_before_unseal,
    seal_challenge,
    unseal_and_audit,
)


def _write_private_spec(path: Path, exact: str = "sin(pi*x)*cos(pi*y)") -> None:
    spec = {
        "challenge_id": "unit_test_case",
        "domain": [0.0, 1.0, 0.0, 1.0],
        "diffusion": "1 + 0.5*x",
        "exact_solution": exact,
        "boundary_types": {
            "bottom": {"type": "dirichlet"},
            "right": {"type": "neumann"},
            "top": {"type": "robin", "beta": "1.5"},
            "left": {"type": "dirichlet"},
        },
        "target_l2": 1e-3,
        "target_boundary_l2": 5e-3,
    }
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")


def test_seal_strips_exact_solution_and_binds_salted_commitment(tmp_path: Path) -> None:
    spec_path = tmp_path / "private_spec.json"
    _write_private_spec(spec_path)
    pub = tmp_path / "problem.md"
    comm = tmp_path / "commitment.json"
    sec = tmp_path / "secret_key.json"

    commitment = seal_challenge(spec_path, pub, comm, sec, fmt="chinese")
    text = pub.read_text(encoding="utf-8")
    assert text.startswith("二维矩形扩散")
    assert "exact_solution" not in text
    assert commitment["protocol"] == "sciagent-blind-v1"
    assert len(commitment["salted_secret_sha256"]) == 64

    sec_obj = json.loads(sec.read_text(encoding="utf-8"))
    assert sec_obj["exact_solution"] == "sin(pi*x)*cos(pi*y)"
    assert sec_obj["salted_secret_sha256"] == commitment["salted_secret_sha256"]


def test_certify_rejects_secret_leak_inside_run_dir(tmp_path: Path) -> None:
    spec_path = tmp_path / "private_spec.json"
    _write_private_spec(spec_path)
    pub = tmp_path / "problem.md"
    comm = tmp_path / "commitment.json"
    sec = tmp_path / "secret_key.json"
    seal_challenge(spec_path, pub, comm, sec, fmt="json")

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "problem.md").write_text(pub.read_text(encoding="utf-8"), encoding="utf-8")
    (run_dir / "results.json").write_text(
        json.dumps({"error_measure": "adjacent_grid_l2_estimate", "target_l2": 1e-3, "estimates": [], "selected": None}),
        encoding="utf-8",
    )
    (run_dir / "candidate.cpp").write_text("// solver\n", encoding="utf-8")
    # Inject a leaked secret file into run_dir
    (run_dir / "leaked_secret.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Zero-leakage violation"):
        certify_before_unseal(run_dir, comm, tmp_path / "receipt.json")


def test_unseal_rejects_tampered_artifact_or_wrong_secret(tmp_path: Path) -> None:
    spec_path = tmp_path / "private_spec.json"
    _write_private_spec(spec_path)
    pub = tmp_path / "problem.md"
    comm = tmp_path / "commitment.json"
    sec = tmp_path / "secret_key.json"
    seal_challenge(spec_path, pub, comm, sec, fmt="chinese")

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "problem.md").write_bytes(pub.read_bytes())
    (run_dir / "results.json").write_text(
        json.dumps({"error_measure": "adjacent_grid_l2_estimate", "target_l2": 1e-3, "estimates": [], "selected": None}),
        encoding="utf-8",
    )
    (run_dir / "candidate.cpp").write_text("// solver\n", encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    certify_before_unseal(run_dir, comm, receipt)

    # Tamper post-freeze artifact
    (run_dir / "candidate.cpp").write_text("// tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Post-freeze tampering"):
        unseal_and_audit(run_dir, receipt, comm, sec, tmp_path / "audit.json")

    # Restore candidate.cpp, supply wrong secret key
    (run_dir / "candidate.cpp").write_text("// solver\n", encoding="utf-8")
    wrong_sec = tmp_path / "wrong_secret.json"
    sec_obj = json.loads(sec.read_text(encoding="utf-8"))
    sec_obj["exact_solution"] = "x + y"
    wrong_sec.write_text(json.dumps(sec_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="Secret key does not match"):
        unseal_and_audit(run_dir, receipt, comm, wrong_sec, tmp_path / "audit.json")


def test_lit1_heuristic_between_1_5795e4_and_1_6012e4_must_abstain(tmp_path: Path) -> None:
    """Regression test from blind_suite_summary.json: heuristic 1.5795e-4 < true 1.6012e-4.

    At target_l2 = 1.59e-4, adjacent-grid Richardson alone MUST NOT trigger DELIVER.
    """
    spec = {
        "challenge_id": "lit1_tight_regression",
        "domain": [0.0, 1.0, 0.0, 1.0],
        "diffusion": "1 + 0.5*x + 0.25*y",
        "exact_solution": "sin(pi*x)*cos(pi*y) + 0.2*x**2*y",
        "boundary_types": {
            "bottom": {"type": "dirichlet"},
            "right": {"type": "neumann"},
            "top": {"type": "robin", "beta": "1.5"},
            "left": {"type": "dirichlet"},
        },
        "target_l2": 1.59e-4,
        "target_boundary_l2": 0.1,
    }
    spec_path = tmp_path / "lit1_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    pub = tmp_path / "problem.md"
    comm = tmp_path / "commitment.json"
    sec = tmp_path / "secret_key.json"
    seal_challenge(spec_path, pub, comm, sec, fmt="chinese")

    run_dir = tmp_path / "run_lit1"
    run_dir.mkdir()
    (run_dir / "problem.md").write_bytes(pub.read_bytes())
    # Construct estimates whose Richardson upper (safety=3.0) equals 1.579512e-4 <= 1.59e-4
    # (1.579512e-4 / 3) * (2^2 - 1) = 1.579512e-4
    adj_n64 = 1.5795122548148204e-4 / 1.25
    adj_n32 = 4.0 * adj_n64
    (run_dir / "results.json").write_text(
        json.dumps({
            "error_measure": "adjacent_grid_l2_estimate",
            "target_l2": 1.59e-4,
            "estimates": [
                {"n": 32, "estimated_l2": adj_n32},
                {"n": 64, "estimated_l2": adj_n64},
            ],
            "selected": {"n": 64, "estimated_l2": adj_n64},
        }),
        encoding="utf-8",
    )
    (run_dir / "candidate.cpp").write_text("// solver\n", encoding="utf-8")

    receipt = tmp_path / "receipt.json"
    res_no_cfac = certify_before_unseal(run_dir, comm, receipt)
    assert res_no_cfac["heuristic_upper_est"] <= 1.59e-4
    assert res_no_cfac["delivery_decision"].startswith("ABSTAIN")

    # Unverified raw float cfac_l2_upper (above or below target_l2) without CFAC certificate MUST STILL ABSTAIN
    res_over = certify_before_unseal(run_dir, comm, receipt, cfac_l2_upper=1.62e-4)
    assert res_over["delivery_decision"].startswith("ABSTAIN")

    # Unverified raw float cfac_l2_upper (in results.json or arg) without CFAC certificate MUST STILL ABSTAIN
    res_raw = certify_before_unseal(run_dir, comm, receipt, cfac_l2_upper=1.40e-4)
    assert res_raw["delivery_decision"].startswith("ABSTAIN")
    assert res_raw["cfac_verified"] is False


def _write_mfem_p1_gf(path: Path, values) -> None:
    lines = [
        "FiniteElementSpace",
        "FiniteElementCollection: H1_2D_P1",
        "VDim: 1",
        "Ordering: 0",
        "",
    ]
    lines.extend(f"{float(v):.17g}" for v in values)
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def _solve_q1_from_public_spec(public_spec: dict, n: int):
    """Assemble and solve Q1 FEM on (0,1)^2 strictly from public problem.md data."""
    from fractions import Fraction as Q
    import numpy as np
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    from experiments.mfem_ex1_local.manufactured import X, Y, expression, parse_expression
    import sympy as sp

    h = 1.0 / n
    nv = (n + 1) ** 2
    kappa = float(sp.N(expression(public_spec["diffusion"])))
    f_fn = sp.lambdify((X, Y), expression(public_spec["source"]), "numpy")
    pts, wts = np.polynomial.legendre.leggauss(4)
    r, w = (pts + 1.0) / 2.0, wts / 2.0
    phi1d = np.stack([1.0 - r, r], axis=1)
    dphi1d = np.array([[-1.0, 1.0]] * len(r)) / h

    K = lil_matrix((nv, nv), dtype=float)
    rhs = np.zeros(nv, dtype=float)
    for iy in range(n):
        for ix in range(n):
            nodes = [
                iy * (n + 1) + ix,
                iy * (n + 1) + (ix + 1),
                (iy + 1) * (n + 1) + ix,
                (iy + 1) * (n + 1) + (ix + 1),
            ]
            x_q = (ix + r[:, None]) * h
            y_q = (iy + r[None, :]) * h
            f_q = np.broadcast_to(f_fn(x_q, y_q), (len(r), len(r)))
            for ay in range(2):
                for ax in range(2):
                    a = ay * 2 + ax
                    phi_a = phi1d[:, ax][:, None] * phi1d[:, ay][None, :]
                    dax = dphi1d[:, ax][:, None] * phi1d[:, ay][None, :]
                    day = phi1d[:, ax][:, None] * dphi1d[:, ay][None, :]
                    rhs[nodes[a]] += float(np.sum(f_q * phi_a * w[:, None] * w[None, :]) * (h * h))
                    for by in range(2):
                        for bx in range(2):
                            b = by * 2 + bx
                            dbx = dphi1d[:, bx][:, None] * phi1d[:, by][None, :]
                            dby = phi1d[:, bx][:, None] * dphi1d[:, by][None, :]
                            val = float(np.sum((dax * dbx + day * dby) * w[:, None] * w[None, :]) * (h * h) * kappa)
                            K[nodes[a], nodes[b]] += val

    dirichlet = set()
    for side, edge in public_spec["boundary"].items():
        if side == "bottom":
            idx = [i for i in range(n + 1)]
            var, s_vals = X, (r + np.arange(n)[:, None]) * h
        elif side == "top":
            idx = [n * (n + 1) + i for i in range(n + 1)]
            var, s_vals = X, (r + np.arange(n)[:, None]) * h
        elif side == "left":
            idx = [j * (n + 1) for j in range(n + 1)]
            var, s_vals = Y, (r + np.arange(n)[:, None]) * h
        else:
            idx = [j * (n + 1) + n for j in range(n + 1)]
            var, s_vals = Y, (r + np.arange(n)[:, None]) * h
        if edge["type"] == "dirichlet":
            dirichlet.update(idx)
        else:
            g_fn = sp.lambdify(var, parse_expression(edge["value"]), "numpy")
            g_q = np.broadcast_to(g_fn(s_vals), (n, len(r)))
            for k in range(n):
                rhs[idx[k]] += float(np.sum(g_q[k] * (1.0 - r) * w) * h)
                rhs[idx[k + 1]] += float(np.sum(g_q[k] * r * w) * h)

    free = [i for i in range(nv) if i not in dirichlet]
    u_free = spsolve(K.tocsr()[free][:, free], rhs[free])
    primal = [Q(0)] * nv
    for i, val in zip(free, u_free):
        primal[i] = Q(float(val))
    return tuple(primal)


def test_constant_coeff_mixed_dn_blind_seal_certify_and_wrong_boundary_reject(tmp_path: Path) -> None:
    """Third-party constant-coefficient mixed D/N blind test: seal -> real solve -> certify -> unseal."""
    import math
    from experiments.mfem_ex1_local.run import create_mesh
    from experiments.mfem_ex1_local.select_mesh import read_problem
    from research.cfac.mixed_study import reconstruct_equilibrated_rt0
    from sciagent.blind_protocol import _build_mixed_problem_from_public_spec

    # Role 1 (Examiner): Seal an external polynomial constant-diffusion mixed D/N challenge
    spec = {
        "challenge_id": "ext_mixed_dn_const",
        "domain": [0.0, 1.0, 0.0, 1.0],
        "diffusion": "1",
        "exact_solution": "x*(2 - 0.75*x**2)*y*(1 - y)",
        "boundary_types": {
            "bottom": {"type": "dirichlet"},
            "right": {"type": "neumann"},
            "top": {"type": "dirichlet"},
            "left": {"type": "dirichlet"},
        },
        "target_l2": 0.01,
        "target_boundary_l2": 0.1,
    }
    spec_path = tmp_path / "ext_mixed.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    pub = tmp_path / "problem.md"
    comm = tmp_path / "commitment.json"
    sec = tmp_path / "secret_key.json"
    seal_challenge(spec_path, pub, comm, sec, fmt="chinese")

    # Role 2 (Solver): Solve strictly from frozen public problem.md (no exact_solution access)
    run_dir = tmp_path / "run_ext"
    run_dir.mkdir()
    (run_dir / "problem.md").write_bytes(pub.read_bytes())
    (run_dir / "candidate.cpp").write_text("// real CFAC P1+RT0 blind solve\n", encoding="utf-8")

    public_spec = read_problem(run_dir / "problem.md")
    assert "exact_solution" not in public_spec

    primals = {}
    for lvl in (8, 16):
        prob_lvl = _build_mixed_problem_from_public_spec(public_spec, lvl)
        primal_lvl = _solve_q1_from_public_spec(public_spec, lvl)
        primals[lvl] = (prob_lvl, primal_lvl)
        gdir = run_dir / f"grid-{lvl}"
        gdir.mkdir()
        create_mesh(gdir / "used.mesh", public_spec["domain"], lvl)
        _write_mfem_p1_gf(gdir / "sol.gf", primal_lvl)

    prob_16, primal_16 = primals[16]
    flux_16 = reconstruct_equilibrated_rt0(prob_16, primal_16)
    (run_dir / "cfac_certificate.json").write_text(
        json.dumps({
            "n": 16,
            "problem_digest": prob_16.digest(),
            "primal": [str(v) for v in primal_16],
            "flux": [str(v) for v in flux_16],
        }),
        encoding="utf-8",
    )
    (run_dir / "results.json").write_text(
        json.dumps({
            "error_measure": "adjacent_grid_l2_estimate",
            "target_l2": 0.01,
            "estimates": [{"n": 8, "estimated_l2": 4e-3}, {"n": 16, "estimated_l2": 1e-3}],
            "selected": {"n": 16, "estimated_l2": 1e-3},
        }),
        encoding="utf-8",
    )

    receipt = tmp_path / "receipt_ext.json"
    cert_res = certify_before_unseal(run_dir, comm, receipt)
    assert cert_res["cfac_verified"] is True
    assert cert_res["pre_unseal_boundary_pass"] is True
    assert cert_res["delivery_decision"] == "DELIVER"
    assert cert_res["p1_l2_upper"] is not None
    assert 3.0e-4 <= cert_res["q1_conversion_l2_upper"] <= 4.0e-4
    assert cert_res["q1_total_l2_upper"] >= cert_res["p1_l2_upper"] + cert_res["q1_conversion_l2_upper"] - 1e-15
    assert cert_res["certified_l2_upper"] == cert_res["q1_total_l2_upper"] <= 0.01
    assert "cfac_certificate.json" in cert_res["artifact_sha256"]

    # Role 3 (Auditor): Unseal secret_key and audit frozen artifacts & true L2
    audit = unseal_and_audit(run_dir, receipt, comm, sec, tmp_path / "audit_ext.json")
    assert audit["audit_verdict"] == "VERIFIED_DELIVERY"
    assert audit["false_acceptance"] is False
    assert audit["thresholds_met"] is True
    assert audit["true_l2"] <= cert_res["certified_l2_upper"]

    # Boundary-case regression: tightened tolerance 0.0041 (below P1+Q1_conv ~0.00430, above P1 ~0.00397)
    tight_spec = dict(spec)
    tight_spec["challenge_id"] = "ext_mixed_dn_tight_q1"
    tight_spec["target_l2"] = 0.0041
    t_spec_path = tmp_path / "tight_mixed.json"
    t_spec_path.write_text(json.dumps(tight_spec, indent=2), encoding="utf-8")
    t_pub, t_comm, t_sec = tmp_path / "t_prob.md", tmp_path / "t_comm.json", tmp_path / "t_sec.json"
    seal_challenge(t_spec_path, t_pub, t_comm, t_sec, fmt="chinese")
    t_run = tmp_path / "run_tight"
    t_run.mkdir()
    (t_run / "problem.md").write_bytes(t_pub.read_bytes())
    (t_run / "candidate.cpp").write_text("// tight\n", encoding="utf-8")
    (t_run / "cfac_certificate.json").write_text((run_dir / "cfac_certificate.json").read_text(encoding="utf-8"), encoding="utf-8")
    (t_run / "results.json").write_text(
        json.dumps({
            "error_measure": "adjacent_grid_l2_estimate",
            "target_l2": 0.0041,
            "estimates": [{"n": 8, "estimated_l2": 4e-3}, {"n": 16, "estimated_l2": 1e-3}],
            "selected": {"n": 16, "estimated_l2": 1e-3},
        }),
        encoding="utf-8",
    )
    t_g16 = t_run / "grid-16"
    t_g16.mkdir()
    create_mesh(t_g16 / "used.mesh", tight_spec["domain"], 16)
    _write_mfem_p1_gf(t_g16 / "sol.gf", primal_16)
    from sciagent.blind_protocol import generate_cfac_certificate_for_run
    generate_cfac_certificate_for_run(t_run, read_problem(t_run / "problem.md"), 16)
    t_cert = certify_before_unseal(t_run, t_comm, tmp_path / "receipt_tight.json")
    assert t_cert["cfac_verified"] is True
    assert t_cert["p1_l2_upper"] < 0.0041 < t_cert["q1_total_l2_upper"]
    assert t_cert["delivery_decision"] == "ABSTAIN_UNDER_BUDGET"

    # Negative control: missing deliverable (missing grid-16/sol.gf) -> ABSTAIN_MISSING_DELIVERABLE
    miss_run = tmp_path / "run_missing"
    miss_run.mkdir()
    (miss_run / "problem.md").write_bytes(pub.read_bytes())
    (miss_run / "results.json").write_text((run_dir / "results.json").read_text(encoding="utf-8"), encoding="utf-8")
    (miss_run / "cfac_certificate.json").write_text((run_dir / "cfac_certificate.json").read_text(encoding="utf-8"), encoding="utf-8")
    miss_cert = certify_before_unseal(miss_run, comm, tmp_path / "receipt_miss.json")
    assert miss_cert["delivery_decision"] == "ABSTAIN_MISSING_DELIVERABLE"

    # Negative control: certificate & sol.gf mismatch -> ABSTAIN_CERTIFICATE_FIELD_MISMATCH
    mismatch_run = tmp_path / "run_mismatch"
    mismatch_run.mkdir()
    (mismatch_run / "problem.md").write_bytes(pub.read_bytes())
    (mismatch_run / "results.json").write_text((run_dir / "results.json").read_text(encoding="utf-8"), encoding="utf-8")
    (mismatch_run / "cfac_certificate.json").write_text((run_dir / "cfac_certificate.json").read_text(encoding="utf-8"), encoding="utf-8")
    mm_g16 = mismatch_run / "grid-16"
    mm_g16.mkdir()
    create_mesh(mm_g16 / "used.mesh", spec["domain"], 16)
    _write_mfem_p1_gf(mm_g16 / "sol.gf", [float(v) + 0.05 for v in primal_16])
    mm_cert = certify_before_unseal(mismatch_run, comm, tmp_path / "receipt_mm.json")
    assert mm_cert["delivery_decision"] == "ABSTAIN_CERTIFICATE_FIELD_MISMATCH"

    # Negative control: results.json tolerance mismatch with frozen problem.md -> ABSTAIN_FROZEN_TOLERANCE_MISMATCH
    tol_run = tmp_path / "run_tol_mismatch"
    tol_run.mkdir()
    (tol_run / "problem.md").write_bytes(pub.read_bytes())
    (tol_run / "cfac_certificate.json").write_text((run_dir / "cfac_certificate.json").read_text(encoding="utf-8"), encoding="utf-8")
    tol_g16 = tol_run / "grid-16"
    tol_g16.mkdir()
    create_mesh(tol_g16 / "used.mesh", spec["domain"], 16)
    _write_mfem_p1_gf(tol_g16 / "sol.gf", primal_16)
    (tol_run / "results.json").write_text(
        json.dumps({
            "error_measure": "adjacent_grid_l2_estimate",
            "target_l2": 0.5,
            "estimates": [{"n": 8, "estimated_l2": 4e-3}, {"n": 16, "estimated_l2": 1e-3}],
            "selected": {"n": 16, "estimated_l2": 1e-3},
        }),
        encoding="utf-8",
    )
    tol_cert = certify_before_unseal(tol_run, comm, tmp_path / "receipt_tol.json")
    assert tol_cert["delivery_decision"] == "ABSTAIN_FROZEN_TOLERANCE_MISMATCH"

    # Negative control: forged cfac_l2_upper without valid certificate cannot deliver
    bad_run = tmp_path / "run_forged"
    bad_run.mkdir()
    (bad_run / "problem.md").write_bytes(pub.read_bytes())
    (bad_run / "candidate.cpp").write_text("// forged\n", encoding="utf-8")
    (bad_run / "results.json").write_text(
        json.dumps({
            "error_measure": "adjacent_grid_l2_estimate",
            "target_l2": 0.01,
            "cfac_l2_upper": 1e-9,
            "estimates": [{"n": 8, "estimated_l2": 4e-3}, {"n": 16, "estimated_l2": 1e-3}],
            "selected": {"n": 16, "estimated_l2": 1e-3},
        }),
        encoding="utf-8",
    )
    bad_g16 = bad_run / "grid-16"
    bad_g16.mkdir()
    create_mesh(bad_g16 / "used.mesh", spec["domain"], 16)
    _write_mfem_p1_gf(bad_g16 / "sol.gf", primal_16)
    forged_cert = certify_before_unseal(bad_run, comm, tmp_path / "receipt_forged.json", cfac_l2_upper=1e-9)
    assert forged_cert["cfac_verified"] is False
    assert forged_cert["delivery_decision"] == "ABSTAIN_NO_CERTIFIED_UPPER"

    # Negative control: wrong boundary type (top flipped from dirichlet to neumann) must fail closed
    wrong_spec = dict(spec)
    wrong_spec["challenge_id"] = "ext_mixed_dn_wrong_bc"
    wrong_spec["boundary_types"] = {
        "bottom": {"type": "dirichlet"},
        "right": {"type": "neumann"},
        "top": {"type": "neumann"},
        "left": {"type": "dirichlet"},
    }
    w_spec_path = tmp_path / "wrong_mixed.json"
    w_spec_path.write_text(json.dumps(wrong_spec, indent=2), encoding="utf-8")
    w_pub, w_comm, w_sec = tmp_path / "w_problem.md", tmp_path / "w_comm.json", tmp_path / "w_sec.json"
    seal_challenge(w_spec_path, w_pub, w_comm, w_sec, fmt="chinese")

    w_run = tmp_path / "run_wrong_bc"
    w_run.mkdir()
    (w_run / "problem.md").write_bytes(w_pub.read_bytes())
    (w_run / "candidate.cpp").write_text("// wrong bc\n", encoding="utf-8")
    (w_run / "results.json").write_text((run_dir / "results.json").read_text(encoding="utf-8"), encoding="utf-8")
    (w_run / "cfac_certificate.json").write_text((run_dir / "cfac_certificate.json").read_text(encoding="utf-8"), encoding="utf-8")
    w_g16 = w_run / "grid-16"
    w_g16.mkdir()
    create_mesh(w_g16 / "used.mesh", spec["domain"], 16)
    _write_mfem_p1_gf(w_g16 / "sol.gf", primal_16)
    w_cert = certify_before_unseal(w_run, w_comm, tmp_path / "receipt_wrong_bc.json")
    assert w_cert["cfac_verified"] is False
    assert w_cert["pre_unseal_boundary_pass"] is False
    assert w_cert["delivery_decision"] != "DELIVER"

