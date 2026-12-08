"""Recheck the archived unit-square RT1 fields under a separate L2 tolerance."""

import argparse
from fractions import Fraction as Q
import json
from math import sqrt
from pathlib import Path

from cfac.enrichment import EnrichmentRequest, RTMoments
from cfac.prototype import uniform_mesh
from cfac.rt1_checker import RT1Checker
from cfac.spec import Problem


def replay(root, tolerance):
    checker = RT1Checker()
    for load in ("constant", "split"):
        archive = root / load / "result"
        protocol = json.loads((archive / "protocol.json").read_bytes())
        problems = {}
        for n in (4, 16):
            mesh = uniform_mesh(n)
            loads = [1 if load == "constant" or sum(mesh.vertices[i][0] for i in tri) < Q(3, 2)
                     else 2 for tri in mesh.triangles]
            problem = Problem(mesh, loads, protocol["diffusion"], protocol["epsilon"], 3)
            if problem.digest() != protocol["meshes"][str(n)]:
                raise ValueError("Archived mesh or PDE digest does not match")
            problems[n] = problem
        for row in json.loads((archive / "certified.json").read_bytes()):
            problem = problems[row["n"]]
            request = EnrichmentRequest(problem, problem.digest(), row["state_digest"],
                                        row["field"], row["rt0_flux"], 1)
            candidate = RTMoments(problem.digest(), row["state_digest"], 1,
                                  row["rt1_faces"], row["rt1_cells"])
            result = checker.verify_l2(request, candidate, row["rt1_digest"], tolerance)
            if result.energy.upper_sq != Q(row["rt1_upper_sq"]):
                raise ValueError("Energy certificate did not reproduce the archived bound")
            yield {"load": load, "backend": row["backend"], "level": row["label"],
                   "problem_sha256": problem.digest(), "rt1_sha256": candidate.digest(),
                   "status": result.status, "energy_upper_sq": str(result.energy.upper_sq),
                   "l2_upper_sq": str(result.upper_sq), "l2_upper_display": sqrt(float(result.upper_sq))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--tolerance", type=Q, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(replay(args.archive, args.tolerance))
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump({"domain": "homogeneous Dirichlet unit square", "tolerance": str(args.tolerance),
                   "records": rows}, handle, indent=2)
        handle.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
