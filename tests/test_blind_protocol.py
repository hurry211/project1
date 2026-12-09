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
    assert res_no_cfac["delivery_decision"] == "ABSTAIN_NO_CERTIFIED_UPPER"

    # With an independent rigorous CFAC L2 upper exceeding 1.59e-4 -> ABSTAIN_UNDER_BUDGET
    res_over = certify_before_unseal(run_dir, comm, receipt, cfac_l2_upper=1.62e-4)
    assert res_over["delivery_decision"] == "ABSTAIN_UNDER_BUDGET"

    # Only when an independent rigorous CFAC L2 upper <= target_l2 -> DELIVER
    res_ok = certify_before_unseal(run_dir, comm, receipt, cfac_l2_upper=1.40e-4)
    assert res_ok["delivery_decision"] == "DELIVER"


def test_constant_coeff_mixed_dn_blind_seal_certify_and_wrong_boundary_reject(tmp_path: Path) -> None:
    """Third-party constant-coefficient mixed D/N blind test using tightened verify_mixed_l2."""
    from fractions import Fraction as Q
    import math
    from cfac.mixed_checker import MixedProblem, verify_mixed_l2
    from cfac.prototype import uniform_mesh
    from research.cfac.mixed_study import (
        build_mixed_problem,
        manufactured_catalog,
        reconstruct_equilibrated_rt0,
        solve_primal_p1,
    )

    # Seal an external polynomial constant-diffusion mixed D/N challenge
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

    case = manufactured_catalog()[0]  # M1_3D_1N matching the same exact polynomial
    mesh = uniform_mesh(16)
    prob, _, _ = build_mixed_problem(mesh, Q(1), Q(1, 100), case["u_poly"], case["boundary_types"])
    primal = solve_primal_p1(prob)
    flux = reconstruct_equilibrated_rt0(prob, primal)
    l2_cert = verify_mixed_l2(prob, prob.digest(), primal, flux, Q(1, 100))
    assert l2_cert.status == "PASS"
    cfac_upper = math.sqrt(float(l2_cert.upper_sq))
    assert cfac_upper <= 0.01

    run_dir = tmp_path / "run_ext"
    run_dir.mkdir()
    (run_dir / "problem.md").write_bytes(pub.read_bytes())
    (run_dir / "results.json").write_text(
        json.dumps({
            "error_measure": "adjacent_grid_l2_estimate",
            "target_l2": 0.01,
            "estimates": [{"n": 8, "estimated_l2": 4e-3}, {"n": 16, "estimated_l2": 1e-3}],
            "selected": {"n": 16, "estimated_l2": 1e-3},
        }),
        encoding="utf-8",
    )
    (run_dir / "candidate.cpp").write_text("// solver\n", encoding="utf-8")
    receipt = tmp_path / "receipt_ext.json"
    cert_res = certify_before_unseal(run_dir, comm, receipt, cfac_l2_upper=cfac_upper)
    assert cert_res["delivery_decision"] == "DELIVER"

    # Negative control: wrong boundary type (flip top from dirichlet to neumann) must fail closed
    bad_btypes = dict(case["boundary_types"])
    bad_btypes["top"] = "neumann"
    bad_prob = MixedProblem(
        mesh, prob.loads, Q(1), Q(1, 100), bad_btypes, {**prob.neumann_data, "top": (Q(0),)}, source_poly=prob.source_poly
    )
    bad_l2 = verify_mixed_l2(bad_prob, bad_prob.digest(), primal, flux, Q(1, 100))
    assert bad_l2.status != "PASS"
    bad_upper = math.sqrt(float(bad_l2.upper_sq))
    assert bad_upper > 0.01
    bad_cert = certify_before_unseal(run_dir, comm, tmp_path / "receipt_bad.json", cfac_l2_upper=bad_upper)
    assert bad_cert["delivery_decision"] == "ABSTAIN_UNDER_BUDGET"

