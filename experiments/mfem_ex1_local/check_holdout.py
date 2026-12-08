"""Freeze a rectangular boundary run, then compare it with a withheld analytic solution."""

import argparse
import json
from pathlib import Path

import sympy as sp

from boundary_study import BoundaryData
from manufactured import expression
from run import SIDES, digest, field_values
from select_mesh import LEVELS, interpolate_fine, mesh_error, read_problem


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot(run):
    spec = read_problem(run / "problem.md")
    results = read_json(run / "results.json")
    if "exact_solution" in spec or "geometry" in spec or "boundary" not in spec:
        raise ValueError("Expected an explicit-data rectangular boundary study")
    if results["error_measure"] != "adjacent_grid_l2_estimate":
        raise ValueError("The candidate must select a grid without the reference expression")
    selected = results["selected"]
    files = ["problem.md", "results.json", "candidate.cpp"]
    if selected is not None:
        n = selected["n"]
        if n not in LEVELS:
            raise ValueError("Selected grid is outside the registered refinement sequence")
        files.extend(f"grid-{n}/{name}" for name in ("used.mesh", "sol.gf", "verdict.json"))
    return {"selected": selected, "sha256": {name: digest(run / name) for name in files}}


def compare(run, frozen, reference):
    if snapshot(run) != frozen["candidate"]:
        raise ValueError("Candidate records changed after freezing")
    if digest(reference) != frozen["reference_sha256"]:
        raise ValueError("Reference does not match the original commitment")
    spec = read_problem(run / "problem.md")
    candidate = BoundaryData(spec)
    reference_spec = {key: value for key, value in spec.items() if key != "source"}
    reference_spec["exact_solution"] = reference.read_text(encoding="utf-8").strip()
    reference_spec["boundary"] = {side: {key: value for key, value in edge.items() if key != "value"}
                                  for side, edge in spec["boundary"].items()}
    analytic = BoundaryData(reference_spec)
    if sp.simplify(expression(candidate.data["source"]) - expression(analytic.data["source"])) != 0:
        raise ValueError("Reference does not satisfy the frozen source term")
    for side in SIDES:
        if sp.simplify(candidate.rhs_expressions[side] - analytic.rhs_expressions[side]) != 0:
            raise ValueError(f"Reference does not satisfy the frozen {side} boundary condition")

    selected = frozen["candidate"]["selected"]
    if selected is None:
        return {"status": "candidate_unresolved", "verification": "analytic_reference",
                "target_l2": spec["target_l2"], "target_boundary_l2": spec["target_boundary_l2"]}
    n = selected["n"]
    grid = run / f"grid-{n}"
    if issue := mesh_error(grid / "used.mesh", n, spec["domain"]):
        raise ValueError(f"Frozen candidate mesh failed inspection: {issue}")
    values = field_values(grid / "sol.gf", n)
    error = float(analytic.true_l2(interpolate_fine(values, n), reference_mean=analytic.reference_mean))
    checks = candidate.check_boundary(values, n, spec)
    thresholds_met = (error <= spec["target_l2"] and checks["strong_boundary_target_met"]
                      and checks["dirichlet_pass"] and checks["natural_weak_pass"]
                      and checks["residual_pass"] and checks.get("mean_pass", True))
    return {"status": "reference_passed" if thresholds_met else "reference_rejected",
            "verification": "analytic_reference", "grid_n": n, "dofs": (n+1)**2,
            "estimated_l2": selected["estimated_l2"], "true_l2": error,
            "target_l2": spec["target_l2"], "target_boundary_l2": spec["target_boundary_l2"],
            "negative_controls": {name: record["rejected_by"] for name, record in
                                  read_json(run / "results.json").get("negative_controls", {}).items()},
            **checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="record artifacts before opening the reference")
    freeze.add_argument("run", type=Path)
    freeze.add_argument("reference_sha256")
    freeze.add_argument("receipt", type=Path)
    check = commands.add_parser("compare", help="check the frozen field against the committed reference")
    check.add_argument("run", type=Path)
    check.add_argument("receipt", type=Path)
    check.add_argument("reference", type=Path)
    check.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        sha256 = args.reference_sha256.lower()
        if len(sha256) != 64 or any(char not in "0123456789abcdef" for char in sha256):
            parser.error("reference_sha256 must be a SHA-256 hex digest")
        result = {"candidate": snapshot(args.run), "reference_sha256": sha256}
        output = args.receipt
    else:
        result = compare(args.run, read_json(args.receipt), args.reference)
        output = args.output
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(output)
    return 2 if args.command == "compare" and result["status"] != "reference_passed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
