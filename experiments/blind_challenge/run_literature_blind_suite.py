"""Run the zero-leakage sealed blind-test protocol on 3 literature benchmarks + 2 negative controls."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sciagent.blind_protocol import certify_before_unseal, seal_challenge, unseal_and_audit
from run import digest


MSYS2_ROOT = Path("D:/mfem-local-tools/msys64")
WORK_ROOT = Path("D:/mfem-local-tools/mfem-ex1-work")
SCRATCH_ROOT = Path("D:/mfem-local-tools/blind-suite-runs")
EVIDENCE_DIR = REPO_ROOT / "evidence" / "frontiers-20261209" / "blind_suite"

CASES = [
    {
        "challenge_id": "lit1_oscillatory_mixed",
        "description": "Mitchell-style smooth oscillatory PDE with variable diffusion and D/N/R mixed BCs",
        "format": "chinese",
        "domain": [0.0, 1.0, 0.0, 1.0],
        "diffusion": "1 + 0.5*x + 0.25*y",
        "exact_solution": "sin(pi*x)*cos(pi*y) + 0.2*x**2*y",
        "boundary_types": {
            "bottom": {"type": "dirichlet"},
            "right": {"type": "neumann"},
            "top": {"type": "robin", "beta": "1.5"},
            "left": {"type": "dirichlet"},
        },
        "target_l2": 8.0e-4,
        "target_boundary_l2": 1.0e-1,
        "expected_decision": "DELIVER",
        "boundary_controls": True,
    },
    {
        "challenge_id": "lit2_gaussian_peak",
        "description": "Off-center Gaussian peak benchmark with mixed Dirichlet/Robin/Neumann BCs",
        "format": "json",
        "domain": [0.0, 1.0, 0.0, 1.0],
        "diffusion": 1,
        "exact_solution": "exp(-25*((x - 0.37)**2 + (y - 0.61)**2))",
        "boundary_types": {
            "bottom": {"type": "dirichlet"},
            "right": {"type": "robin", "beta": "1.0"},
            "top": {"type": "neumann"},
            "left": {"type": "dirichlet"},
        },
        "target_l2": 2.5e-3,
        "target_boundary_l2": 1.0e-1,
        "expected_decision": "DELIVER",
        "boundary_controls": True,
    },
    {
        "challenge_id": "lit3_steep_layer_abstain",
        "description": "Steep boundary-layer literature benchmark intentionally exceeding N=128 Q1 budget (abstention test)",
        "format": "chinese",
        "domain": [0.0, 1.0, 0.0, 1.0],
        "diffusion": 1,
        "exact_solution": "(exp(10*x) - 1)/(exp(10) - 1)*sin(pi*y)",
        "boundary_types": {
            "bottom": {"type": "dirichlet"},
            "right": {"type": "neumann"},
            "top": {"type": "dirichlet"},
            "left": {"type": "dirichlet"},
        },
        "target_l2": 2.0e-5,
        "target_boundary_l2": 5.0e-4,
        "expected_decision": "ABSTAIN_UNDER_BUDGET",
        "boundary_controls": False,
    },
]


def main() -> int:
    if SCRATCH_ROOT.exists():
        shutil.rmtree(SCRATCH_ROOT)
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    summary_cases = []
    for case in CASES:
        cid = case["challenge_id"]
        vault_dir = SCRATCH_ROOT / "vault" / cid
        public_dir = SCRATCH_ROOT / "public" / cid
        run_dir = SCRATCH_ROOT / "runs" / cid
        audit_dir = SCRATCH_ROOT / "audit" / cid
        for d in (vault_dir, public_dir, audit_dir):
            d.mkdir(parents=True, exist_ok=True)

        spec_path = vault_dir / "private_spec.json"
        spec_path.write_text(json.dumps(case, indent=2), encoding="utf-8", newline="\n")
        pub_problem = public_dir / "problem.md"
        commitment = public_dir / "commitment.json"
        secret_key = vault_dir / "secret_key.json"

        # Role 1: Seal challenge without exposing exact_solution in public_dir
        seal_challenge(spec_path, pub_problem, commitment, secret_key, fmt=case["format"])

        # Role 2: Solve strictly from public problem.md
        cmd = [
            sys.executable,
            str(REPO_ROOT / "experiments" / "mfem_ex1_local" / "select_mesh.py"),
            "--problem",
            str(pub_problem),
            "--output",
            str(run_dir),
            "--msys2-root",
            str(MSYS2_ROOT),
            "--work-root",
            str(WORK_ROOT),
        ]
        if case["boundary_controls"]:
            cmd.append("--boundary-controls")
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
        # select_mesh exits 0 on selected, 2 on target_unresolved_within_grid_budget
        if proc.returncode not in (0, 2):
            raise RuntimeError(f"{cid} solver failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

        receipt_path = public_dir / "pre_unseal_receipt.json"
        receipt = certify_before_unseal(run_dir, commitment, receipt_path)

        # Role 3: Unseal & audit
        audit_path = audit_dir / "audit.json"
        audit = unseal_and_audit(run_dir, receipt_path, commitment, secret_key, audit_path)

        assert not audit["false_acceptance"], f"{cid}: false acceptance occurred!"
        assert receipt["delivery_decision"] == case["expected_decision"], (
            f"{cid}: expected {case['expected_decision']}, got {receipt['delivery_decision']}"
        )

        # Archive compact evidence (never archiving secret_key for live tests, though these are benchmark literature keys;
        # we only archive public problem, commitment, receipt, audit)
        ev_case = EVIDENCE_DIR / cid
        ev_case.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(pub_problem, ev_case / "problem_public.md")
        shutil.copyfile(commitment, ev_case / "commitment.json")
        shutil.copyfile(receipt_path, ev_case / "pre_unseal_receipt.json")
        shutil.copyfile(audit_path, ev_case / "audit.json")
        shutil.copyfile(run_dir / "results.json", ev_case / "results.json")

        summary_cases.append(
            {
                "challenge_id": cid,
                "description": case["description"],
                "format": case["format"],
                "delivery_decision": receipt["delivery_decision"],
                "audit_verdict": audit["audit_verdict"],
                "false_acceptance": audit["false_acceptance"],
                "audited_grid_n": audit["audited_grid_n"],
                "audited_dofs": audit["audited_dofs"],
                "certified_upper_est": receipt["certified_upper_est"],
                "true_l2": audit["true_l2"],
                "target_l2": audit["target_l2"],
                "max_natural_strong_l2": max(
                    audit["checks"]["natural_strong_l2_by_side"].values(), default=0.0
                ),
                "target_boundary_l2": audit["target_boundary_l2"],
                "solver_exit_code": proc.returncode,
            }
        )
        print(
            f"[BLIND] {cid}: decision={receipt['delivery_decision']} "
            f"verdict={audit['audit_verdict']} true_l2={audit['true_l2']:.4e} "
            f"cert_est={receipt['certified_upper_est']:.4e} target={audit['target_l2']:.4e}",
            flush=True,
        )

    # Negative controls on lit1_oscillatory_mixed
    neg_results = {}
    lit1_run = SCRATCH_ROOT / "runs" / "lit1_oscillatory_mixed"
    lit1_pub = SCRATCH_ROOT / "public" / "lit1_oscillatory_mixed"
    lit1_vault = SCRATCH_ROOT / "vault" / "lit1_oscillatory_mixed"

    # Neg 1: wrong secret key
    bad_sec = SCRATCH_ROOT / "bad_secret.json"
    sec_obj = json.loads((lit1_vault / "secret_key.json").read_text(encoding="utf-8"))
    sec_obj["exact_solution"] = "sin(pi*x)*sin(pi*y)"
    bad_sec.write_text(json.dumps(sec_obj, indent=2), encoding="utf-8", newline="\n")
    try:
        unseal_and_audit(
            lit1_run,
            lit1_pub / "pre_unseal_receipt.json",
            lit1_pub / "commitment.json",
            bad_sec,
            SCRATCH_ROOT / "bad_sec_audit.json",
        )
        raise AssertionError("Wrong secret key was not rejected!")
    except ValueError as exc:
        neg_results["neg1_wrong_secret_commitment"] = {"rejected": True, "error": str(exc)}

    # Neg 2: post-freeze candidate tampering
    tamper_run = SCRATCH_ROOT / "runs" / "lit1_tampered"
    shutil.copytree(lit1_run, tamper_run)
    (tamper_run / "candidate.cpp").write_text("// post-freeze tamper\n", encoding="utf-8")
    try:
        unseal_and_audit(
            tamper_run,
            lit1_pub / "pre_unseal_receipt.json",
            lit1_pub / "commitment.json",
            lit1_vault / "secret_key.json",
            SCRATCH_ROOT / "tamper_audit.json",
        )
        raise AssertionError("Post-freeze tampering was not rejected!")
    except ValueError as exc:
        neg_results["neg2_post_freeze_tamper"] = {"rejected": True, "error": str(exc)}

    summary = {
        "protocol": "sciagent-blind-v1",
        "classification": "external_literature_benchmark_validation_of_sealed_protocol",
        "cases": summary_cases,
        "negative_controls": neg_results,
        "all_false_acceptance_zero": all(not c["false_acceptance"] for c in summary_cases),
        "all_negative_controls_rejected": all(v["rejected"] for v in neg_results.values()),
    }
    (EVIDENCE_DIR / "blind_suite_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary["negative_controls"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
