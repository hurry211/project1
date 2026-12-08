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
