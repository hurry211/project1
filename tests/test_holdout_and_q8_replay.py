"""Offline replay and parser tests for Chinese holdout studies and Q8 selection cost."""

import importlib
import json
from pathlib import Path
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
EX1_LOCAL = REPO_ROOT / "experiments" / "mfem_ex1_local"
HOLDOUT_EVIDENCE = REPO_ROOT / "evidence" / "holdout-20261208"
Q8_EVIDENCE = REPO_ROOT / "evidence" / "a100-multirhs-20261206"


def _load_ex1_module(name):
    inserted = False
    path_str = str(EX1_LOCAL)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)
        inserted = True
    try:
        return importlib.import_module(name)
    finally:
        if inserted and sys.path and sys.path[0] == path_str:
            sys.path.pop(0)


def test_chinese_labeled_problem_matches_json_case_and_rejects_malformed():
    select_mesh = _load_ex1_module("select_mesh")
    cases = EX1_LOCAL / "cases"
    spec_text = select_mesh.read_problem(cases / "holdout_variable_mixed.txt")
    spec_json = select_mesh.read_problem(cases / "holdout_variable_mixed.md")
    assert spec_text == spec_json

    tight_spec = select_mesh.read_problem(cases / "holdout_tight_variable_mixed.txt")
    assert tight_spec["target_l2"] == pytest.approx(9e-5)

    with pytest.raises(ValueError, match="Missing problem fields"):
        select_mesh.read_labeled_problem("二维矩形扩散\n区域: 0, 1, 0, 1\n")
    with pytest.raises(ValueError, match="Robin conditions require beta"):
        select_mesh.read_labeled_problem(
            "二维矩形扩散\n区域: 0, 1, 0, 1\n扩散系数: 1\n源项: 1\n"
            "下边: Dirichlet 0\n右边: Neumann 0\n上边: Robin 0\n左边: Dirichlet 0\n"
            "场误差目标: 1e-3\n自然边误差目标: 1e-1\n"
        )


def test_frozen_holdout_receipts_match_retained_sha256():
    run_mod = _load_ex1_module("run")
    reference_path = EX1_LOCAL / "cases" / "holdout_variable_mixed.reference.txt"
    expected_ref_sha = run_mod.digest(reference_path)
    for name in ("holdout-text-20261208", "holdout-mixed-20261208", "holdout-tight-20261208"):
        frozen = json.loads((HOLDOUT_EVIDENCE / f"{name}.freeze.json").read_text(encoding="utf-8"))
        assert frozen["reference_sha256"] == expected_ref_sha
        run_dir = HOLDOUT_EVIDENCE / name
        for rel, sha in frozen["candidate"]["sha256"].items():
            assert run_mod.digest(run_dir / rel) == sha


def _assert_close_tree(actual, expected):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected)
        for k in expected:
            _assert_close_tree(actual[k], expected[k])
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        for a, e in zip(actual, expected):
            _assert_close_tree(a, e)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-11, abs=1e-14)
    else:
        assert actual == expected


def test_holdout_analytic_reference_pass_and_tight_tolerance_rejection():
    pytest.importorskip("sympy")
    check_holdout = _load_ex1_module("check_holdout")
    reference_path = EX1_LOCAL / "cases" / "holdout_variable_mixed.reference.txt"
    for name, expected_status in (
        ("holdout-text-20261208", "reference_passed"),
        ("holdout-mixed-20261208", "reference_passed"),
        ("holdout-tight-20261208", "reference_rejected"),
    ):
        frozen = json.loads((HOLDOUT_EVIDENCE / f"{name}.freeze.json").read_text(encoding="utf-8"))
        recorded = json.loads((HOLDOUT_EVIDENCE / f"{name}.reference.json").read_text(encoding="utf-8"))
        verdict = check_holdout.compare(HOLDOUT_EVIDENCE / name, frozen, reference_path)
        assert verdict["status"] == expected_status
        _assert_close_tree(verdict, recorded)


def test_q8_selection_cost_replay_reproduces_archived_report():
    from benchmarks.a100_weekly.replay_selection_cost import build_report

    recorded = json.loads((Q8_EVIDENCE / "selection_cost_replay.json").read_text(encoding="utf-8"))
    rebuilt = build_report(
        sine_csv=Q8_EVIDENCE / "q8_multirhs.csv",
        localized_csv=Q8_EVIDENCE / "localized_q8.csv",
    )
    assert rebuilt == recorded
