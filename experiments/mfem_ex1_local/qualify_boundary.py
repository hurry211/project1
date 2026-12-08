"""Reproduce the Windows boundary-condition qualification in roadmap order."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True

from run import ROOT, digest, write_json


CONTROLS = {
    "boundary_neumann": {"neumann_flux", "outward_normal", "boundary_type"},
    "boundary_robin": {"robin_coefficient", "robin_sign"},
    "boundary_mixed": {"neumann_flux", "outward_normal", "boundary_type", "robin_coefficient", "robin_sign"},
    "boundary_pure_neumann": set(),
}
INVALID_CASES = {
    "boundary_bad_corner": "conflicting_dirichlet_corner",
    "boundary_bad_compatibility": "incompatible_pure_neumann",
}
LEGACY_CASES = ("example1", "rectangle_2x1", "offset_rectangle", "mms_polynomial", "mms_trigonometric",
                "var_polynomial", "var_trigonometric")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_result(path):
    return json.loads((path/"results.json").read_text(encoding="utf-8"))


def verify_archive(path):
    expected = dict((name, sha) for sha, name in
                    (line.split("  ", 1) for line in (path/"SHA256SUMS").read_text(encoding="utf-8").splitlines()))
    files = {file.relative_to(path).as_posix(): file for file in path.rglob("*")
             if file.is_file() and file != path/"SHA256SUMS"}
    require(files.keys() == expected.keys(), f"{path.name}: missing or unlisted archive files")
    for name, file in files.items():
        require(digest(file) == expected[name], f"{path.name}: hash mismatch for {name}")


def execute_case(args, case, *, group="", controls=False, exit_code=0):
    archive = args.output/group/case
    cmd = [sys.executable, str(ROOT/"select_mesh.py"), "--problem", str(ROOT/"cases"/f"{case}.md"),
           "--msys2-root", str(args.msys2_root), "--output", str(archive)]
    if controls:
        cmd.append("--boundary-controls")
    status = subprocess.run(cmd, check=False).returncode
    require(status == exit_code, f"{case}: exit {status}, expected {exit_code}")
    verify_archive(archive)
    return read_result(archive)


def verify_positive(case, result, faults):
    selected = result["selected"]
    require(result["status"] == "selected" and result["error_measure"] == "true_l2",
            f"{case}: failed to select using true L2")
    require(selected["true_l2"] <= result["target_l2"] and
            all(1.9 <= row["observed_order"] <= 2.1 for row in result["estimates"][1:]),
            f"{case}: true error or observed order failed")
    row = next(r for r in result["levels"] if r["n"] == selected["n"])
    require(row["strong_boundary_target_met"] and all(not r["rejected_by"] for r in result["levels"]),
            f"{case}: independent verification failed")
    require(case != "boundary_pure_neumann" or all(r["mean_pass"] for r in result["levels"]),
            f"{case}: mean gauge failed")
    negative = result["negative_controls"]
    require(set(negative) == faults and all(r["converged"] and "natural_weak" in r["rejected_by"]
                                          for r in negative.values()), f"{case}: missed a fault")
    return {"selected": selected, "max_boundary_l2": max(row["natural_strong_l2_by_side"].values()),
            "faults_rejected": sorted(faults)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msys2-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, help="Stage 1 archive root for seven field-hash regressions")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    passed, rejected, regressions = {}, {}, {}

    for case, faults in CONTROLS.items():
        result = execute_case(args, case, controls=bool(faults))
        passed[case] = verify_positive(case, result, faults)
    for case, expected in INVALID_CASES.items():
        result = execute_case(args, case, exit_code=2)
        require(result["status"] == expected and result["selected"] is None,
                f"{case}: wrong rejection reason")
        require(not any((args.output/case).glob("grid-*")), f"{case}: invalid input reached the solver")
        rejected[case] = result
    if args.baseline is not None:
        for case in LEGACY_CASES:
            baseline = args.baseline/case
            verify_archive(baseline)
            old, new = read_result(baseline), execute_case(args, case, group="regression")
            hashes = [r["field_sha256"] for r in old["levels"]]
            require(old["selected"]["n"] == new["selected"]["n"] and
                    hashes == [r["field_sha256"] for r in new["levels"]],
                    f"{case}: selected grid or solution hashes changed")
            regressions[case] = {"selected_grid": new["selected"]["n"], "matching_fields": len(hashes)}
    report = {"status": "passed", "manufactured_cases": passed,
              "rejected_specifications": rejected, "regressions": regressions}
    write_json(args.output/"qualification.json", report)
    print(args.output/"qualification.json")


if __name__ == "__main__":
    main()

