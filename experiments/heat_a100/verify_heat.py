"""Integrate exported Q1/Q2 cells with independent Gauss quadrature."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

T = 0.5
BOUNDARY_TOL = 1e-12
ERROR_AGREEMENT = 1e-6
NEGATIVE_FACTOR = 10.0


def cases():
    for p in (1, 2):
        for n in (8, 16, 32, 64, 128):
            yield f"space-q{p}-n{n}", n, p, 1024, "variable"
    for denominator in (16, 32, 64, 128, 256):
        yield f"time-dt{denominator}", 128, 2, denominator, "variable"
    yield "time-reference-dt2048", 128, 2, 2048, "variable"
    yield "negative-q2-n64", 64, 2, 1024, "wrong-constant"


def read_cells(path, n, p):
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    if raw.shape != (n*n, 4 + (p+1)**2) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid cell count, field size or values in {path}")
    origin = np.rint(raw[:, :2] * n).astype(int)
    if (np.any(origin < 0) or np.any(origin >= n)
            or np.unique(origin, axis=0).shape[0] != n*n
            or not np.allclose(raw[:, :2], origin / n, rtol=0, atol=2e-14)
            or not np.allclose(raw[:, 2:4], (origin + 1) / n, rtol=0, atol=2e-14)):
        raise ValueError(f"Invalid or incomplete mesh geometry in {path}")
    order = np.lexsort((origin[:, 0], origin[:, 1]))
    nodes = raw[order, 4:].reshape(n, n, p+1, p+1)
    if (not np.allclose(nodes[:, :-1, :, -1], nodes[:, 1:, :, 0], rtol=0, atol=2e-14)
            or not np.allclose(nodes[:-1, :, -1, :], nodes[1:, :, 0, :], rtol=0, atol=2e-14)):
        raise ValueError(f"Discontinuous field in {path}")
    return nodes


def boundary_error(nodes, n, p):
    s = (np.arange(n)[:, None] + np.linspace(0, 1, p+1)[None, :]) / n
    return float(max(np.max(np.abs(nodes[0, :, 0, :])),
                     np.max(np.abs(nodes[:, 0, :, 0])),
                     np.max(np.abs(nodes[-1, :, -1, :] - 0.1*T*s)),
                     np.max(np.abs(nodes[:, -1, :, -1] - 0.1*T*s))))


def quadrature(n, p):
    points, weights = np.polynomial.legendre.leggauss(10)
    r, w = (points + 1) / 2, weights / 2
    locations = np.linspace(0, 1, p+1)
    basis = np.ones((len(r), p+1))
    for i, a in enumerate(locations):
        for j, b in enumerate(locations):
            if i != j:
                basis[:, i] *= (r-b)/(a-b)
    coords = (np.arange(n)[:, None] + r[None, :]) / n
    return basis, coords, w


def l2_error(nodes, n, p, reference=None):
    basis, coords, weights = quadrature(n, p)
    if reference is None:
        x, y = coords[None, :, None, :], coords[:, None, :, None]
        exact = np.exp(-T)*np.sin(np.pi*x)*np.sin(np.pi*y) + 0.1*T*x*y
    else:
        nodes = nodes - reference
        exact = 0.0
    values = np.einsum("ai,xyij,bj->xyab", basis, nodes, basis, optimize=True)
    squared = np.einsum("xyab,a,b->", (values-exact)**2, weights, weights, optimize=True)
    return float(np.sqrt(squared) / n)


def solver_metrics(path, n, p, denominator, variant):
    lines = path.read_text(encoding="utf-8").splitlines()
    summaries = [line.split(",")[1:] for line in lines if line.startswith("heat,")]
    if len(summaries) != 1 or len(summaries[0]) != 9:
        raise ValueError(f"Expected one solver summary in {path}")
    first = summaries[0]
    if first[:5] != [str(n), str(p), str(denominator), variant, str((n*p+1)**2)]:
        raise ValueError(f"Solver tag or DOFs disagree in {path}")
    steps = [line.split(",")[1:] for line in lines if line.startswith("step,")]
    if len(steps) != denominator // 2:
        raise ValueError(f"Missing solver steps in {path}")
    for i, (step, time, iterations, residual, converged) in enumerate(steps, 1):
        if (int(step) != i or float(time) != i / denominator or int(iterations) < 0
                or not math.isfinite(float(residual)) or float(residual) < 0 or converged != "1"):
            raise ValueError(f"Invalid or unconverged solve at step {i} in {path}")
    error, peak_iterations, peak_residual, seconds = map(float, first[5:])
    if (not all(math.isfinite(value) and value >= 0 for value in (error, peak_residual, seconds))
            or peak_iterations != max(int(row[2]) for row in steps)
            or peak_residual != max(float(row[3]) for row in steps)):
        raise ValueError(f"Inconsistent solve metrics in {path}")
    return error, int(peak_iterations), peak_residual, seconds


def analyze(root, write=True):
    records = {}
    arrays = {}
    for label, n, p, denominator, variant in cases():
        stem = root / "fields" / label
        nodes = read_cells(stem.with_suffix(".csv"), n, p)
        main_error, iterations, residual, sec = solver_metrics(
            root / "raw" / f"{label}.log", n, p, denominator, variant)
        error, boundary = l2_error(nodes, n, p), boundary_error(nodes, n, p)
        agreement = abs(error-main_error) / error if error > 0 else math.inf
        records[label] = {"case": label, "n": n, "p": p, "dt_denominator": denominator, "variant": variant,
                          "mfem_l2": main_error, "independent_l2": error, "relative_difference": agreement,
                          "max_boundary_error": boundary, "max_iterations": iterations,
                          "max_true_residual": residual, "wall_s": sec, "time_error": None, "order": None,
                          "negative_error_ratio": None, "rejected_at": None,
                          "verification_passed": boundary <= BOUNDARY_TOL and agreement <= ERROR_AGREEMENT}
        arrays[label] = nodes

    spatial_orders = {}
    for p in (1, 2):
        labels = [f"space-q{p}-n{n}" for n in (8, 16, 32, 64, 128)]
        errors = [records[label]["independent_l2"] for label in labels]
        orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
        spatial_orders[p] = orders
        for label, order in zip(labels[1:], orders):
            records[label]["order"] = order

    coarse = arrays["space-q2-n128"]
    fine = arrays["time-reference-dt2048"]
    reference = fine + (fine - coarse)/3
    labels = [f"time-dt{dt}" for dt in (16, 32, 64, 128, 256)]
    errors = [l2_error(arrays[label], 128, 2, reference) for label in labels]
    time_orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
    for label, error in zip(labels, errors):
        records[label]["time_error"] = error
    for label, order in zip(labels[1:], time_orders):
        records[label]["order"] = order

    negative = records["negative-q2-n64"]
    ratio = negative["independent_l2"] / records["space-q2-n64"]["independent_l2"]
    rejected = negative["verification_passed"] and ratio >= NEGATIVE_FACTOR
    negative["negative_error_ratio"] = ratio
    negative["rejected_at"] = "independent physical L2 error relative to matched positive control" if rejected else None
    q1, q2 = (min(spatial_orders[p][-2:]) for p in (1, 2))
    cn = time_orders[-1]
    passed = (all(record["verification_passed"] for record in records.values())
              and q1 >= 1.9 and q2 >= 2.8 and all(1.9 <= order <= 2.1 for order in time_orders) and rejected)
    verdict = {"q1_order": q1, "q2_order": q2, "cn_order": cn, "negative_rejected": rejected,
               "cn_orders": time_orders, "negative_error_ratio": ratio, "status": "DONE" if passed else "FAILED"}
    if not write:
        return verdict
    payload = {**verdict, "runs": list(records.values())}
    (root / "verdicts.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (root / "convergence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(next(iter(records.values()))))
        writer.writeheader()
        writer.writerows(records.values())

    report = ["# E3 — Manufactured variable-diffusion heat equation", "",
              "Verify spatial and temporal accuracy on the unit square through T=0.5.",
              "Q1/Q2 PA with CUDA, PCG+Jacobi at 1e-12, hand-written Crank–Nicolson.",
              "The exact boundary lift xy*t/10 leaves a homogeneous system. The forcing uses endpoint averaging.",
              "Every raw log includes the exact invocation, one record per time step and the MFEM L² error.",
              "The companion CSV exports the mesh cell bounds and nodal field for independent tensor Gauss quadrature.",
              "", "| Case | MFEM L² | Independent L² | Time-only L² | Rate |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for label, row in records.items():
        time_error = "—" if row["time_error"] is None else f"{row['time_error']:.6g}"
        order = "—" if row["order"] is None else f"{row['order']:.4f}"
        report.append(f"| {label} | {row['mfem_l2']:.6g} | {row['independent_l2']:.6g} | {time_error} | {order} |")
    report.extend(["", "Time orders use a same-grid Richardson reference from Δt=1/1024 and Δt=1/2048. "
                   "The physical L² column retains the spatial error floor.",
                   "Space orders use the physical L² error at Δt=1/1024. "
                   "Acceptance uses the smaller of the two finest adjacent rates.",
                   f"Negative case independent L² is {ratio:.4g}× the matched Q2 n=64 control. "
                   f"Rejection at the independent error gate: {rejected}.",
                   f"Maximum allowed boundary error is {BOUNDARY_TOL:.0e}. "
                   f"Maximum allowed relative discrepancy with the MFEM L² is {ERROR_AGREEMENT:.0e}.",
                   f"Overall result: {verdict['status']}."])
    (root / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--write", action="store_true", help="recreate the report, CSV and detailed verdict JSON")
    args = parser.parse_args()
    result = analyze(args.root, write=args.write)
    print(json.dumps(result, indent=2))
    raise SystemExit(result["status"] != "DONE")
