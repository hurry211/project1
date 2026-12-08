#!/usr/bin/env python3
"""Solve rectangular Q1 Poisson and select a grid by the appropriate L2 measurement."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True

from run import (ROOT, SIDES, build, create_mesh, digest, execute, field_values,
                 independent_check, render_solver, toolchain, write_json)

LEVELS = (8, 16, 32, 64, 128)
TEXT_SIDES = dict(zip(("下边", "右边", "上边", "左边"), SIDES))
TEXT_FIELDS = {"区域": "domain", "扩散系数": "diffusion", "源项": "source",
               "场误差目标": "target_l2", "自然边误差目标": "target_boundary_l2"}


def read_labeled_problem(text):
    """Translate the short Chinese rectangle format into the regular boundary specification."""
    _, *lines = text.strip().splitlines()
    fields = {}
    for line in filter(str.strip, lines):
        pieces = re.split(r"[:：]", line, maxsplit=1)
        if len(pieces) != 2:
            raise ValueError(f"Expected a labeled field: {line}")
        label, value = map(str.strip, pieces)
        if label not in TEXT_FIELDS and label not in TEXT_SIDES:
            raise ValueError(f"Unknown problem field: {label}")
        if label in fields or not value:
            raise ValueError(f"Duplicate or empty problem field: {label}")
        fields[label] = value
    missing = (TEXT_FIELDS.keys() | TEXT_SIDES.keys()) - fields.keys()
    if missing:
        raise ValueError(f"Missing problem fields: {', '.join(sorted(missing))}")

    spec = {key: fields[label] for label, key in TEXT_FIELDS.items()}
    spec["domain"] = [float(value) for value in re.split(r"[,，]", spec["domain"])]
    for key in ("target_l2", "target_boundary_l2"):
        spec[key] = float(spec[key])
    boundary = spec["boundary"] = {}
    for label, side in TEXT_SIDES.items():
        match = re.fullmatch(r"(Dirichlet|Neumann|Robin)\s+([^,，]+)(?:[,，]\s*beta\s*=\s*(.+))?", fields[label])
        if not match:
            raise ValueError(f"{label}: use Dirichlet value, Neumann flux or Robin value, beta=coefficient")
        kind, value, beta = match.groups()
        if (kind == "Robin") != (beta is not None):
            raise ValueError(f"{label}: exactly Robin conditions require beta")
        boundary[side] = {"type": kind.lower(), "value": value.strip()}
        if beta is not None:
            boundary[side]["beta"] = beta.strip()
    return spec


def read_problem(path):
    text = path.read_text(encoding="utf-8-sig")
    blocks = re.findall(r"^\x60\x60\x60json\s*\n(.*?)^\x60\x60\x60\s*$",
                        text, re.M | re.S)
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate specification key: {key}")
            result[key] = value
        return result

    if text.strip().split("\n", 1)[0].strip() == "二维矩形扩散":
        spec = read_labeled_problem(text)
    elif len(blocks) == 1:
        spec = json.loads(blocks[0], object_pairs_hook=unique_keys)
    else:
        raise ValueError("The problem must contain exactly one JSON specification or use the labeled rectangle format")
    common = {"domain", "diffusion", "target_l2"}
    if not isinstance(spec, dict):
        raise ValueError("Expected a JSON object")
    keys = set(spec)
    if "geometry" in spec:
        geometry = spec["geometry"]
        is_disk = isinstance(geometry, dict) and geometry.get("type") == "disk"
        required = (common - {"domain"} if is_disk else common) | {"geometry", "boundary", "exact_solution", "target_boundary_l2"}
        if keys != required:
            raise ValueError("Nonrectangular manufactured cases require geometry, exact_solution and boundary data")
        if is_disk:
            from disk_mesh import disk_domain
            spec["domain"] = disk_domain(geometry)
        inputs = [spec["target_boundary_l2"]]
    elif "boundary" in spec:
        required = common | {"boundary", "target_boundary_l2"}
        if keys not in (required | {"source"}, required | {"exact_solution"}):
            raise ValueError("Specify boundary, target_boundary_l2 and one of source or exact_solution")
        inputs = [spec["target_boundary_l2"]]
    elif keys == common | {"source", "dirichlet"}:
        edges = spec["dirichlet"]
        if not isinstance(edges, dict) or set(edges) != set(SIDES):
            raise ValueError("Specify bottom, right, top and left Dirichlet values")
        inputs = list(edges.values())
    elif keys == common | {"exact_solution"}:
        inputs = []
    else:
        raise ValueError("Specify domain, diffusion, target_l2 and either exact_solution or source with dirichlet")
    if "exact_solution" in spec:
        if not isinstance(spec["exact_solution"], str) or not spec["exact_solution"].strip():
            raise ValueError("exact_solution must be a non-empty expression in x and y")
    domain = spec["domain"]
    if not isinstance(domain, list) or len(domain) != 4:
        raise ValueError("domain is [xmin, xmax, ymin, ymax]")
    for key in ("diffusion", "source"):
        if key not in spec:
            continue
        value = spec[key]
        if type(value) in (int, float) and math.isfinite(value):
            if key == "diffusion" and value <= 0:
                raise ValueError("Constant diffusion must be positive")
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a finite number or a nonempty expression")
    scalars = [*domain, *inputs, spec["target_l2"]]
    if not all(type(x) in (int, float) and math.isfinite(x) for x in scalars):
        raise ValueError("All problem parameters must be finite numbers")
    left, right, bottom, top = domain
    dx, dy = right-left, top-bottom
    if not (dx > 0 and dy > 0 and math.isfinite(dx*dy) and dx*dy > 0):
        raise ValueError("The rectangle must have positive finite area")
    if any(span/LEVELS[-1] <= 16*max(math.ulp(a), math.ulp(b))
           for a, b, span in ((left, right, dx), (bottom, top, dy))):
        raise ValueError("Rectangle coordinates cannot resolve the finest grid in double precision")
    if spec["target_l2"] <= 0:
        raise ValueError("The L2 target must be positive")
    if "boundary" in spec and spec["target_boundary_l2"] <= 0:
        raise ValueError("target_boundary_l2 must be positive")
    return {**spec, "order": 1, "levels": list(LEVELS),
            "boundary_abs_tol": 1e-12, "discrete_residual_rel_tol": 2e-8}


def mesh_error(path, n, domain):
    """Check the mesh written by MFEM against the frozen rectangle and grid."""
    lines = [line.partition("#")[0].strip() for line in path.read_text(encoding="ascii").splitlines()]
    lines = [line for line in lines if line]
    size = n+1
    try:
        if lines[lines.index("dimension")+1] != "2":
            return "Mesh is not two-dimensional"
        i = lines.index("vertices")+1
        if int(lines[i]) != size*size:
            return "Unexpected Cartesian vertex count"
        if lines[i+1] == "2":
            start = i+2
        elif lines[i+1:i+6] == ["nodes", "FiniteElementSpace",
                               "FiniteElementCollection: H1_2D_P1", "VDim: 2", "Ordering: 1"]:
            # Partial assembly may export the linear coordinates as a nodal field.
            start = i+6
        else:
            return "Expected two-dimensional linear mesh coordinates"
        nodes = lines[start:start+size*size]
        if len(nodes) != size*size:
            return "Missing vertices"
        left, right, bottom, top = domain
        tol = (8*max(math.ulp(left), math.ulp(right)), 8*max(math.ulp(bottom), math.ulp(top)))
        for k, line in enumerate(nodes):
            x, y = map(float, line.split())
            col, row = k % size, k // size
            expected_x = left + (right-left)*(col/n)
            expected_y = bottom + (top-bottom)*(row/n)
            if not (abs(x-expected_x) <= tol[0] and abs(y-expected_y) <= tol[1]):
                return f"Vertex {k} does not match the requested domain"
        i = lines.index("elements")+1
        if int(lines[i]) != n*n:
            return "Unexpected element count"
        expected_cells = Counter(
            (1, 3, tuple(sorted((j, j+1, j+size, j+size+1))))
            for j in (row*size+col for row in range(n) for col in range(n))
        )
        cells = Counter()
        for line in lines[i+1:i+1+n*n]:
            attr, geom, *vertices = map(int, line.split())
            cells[attr, geom, tuple(sorted(vertices))] += 1
        if cells != expected_cells:
            return "Element connectivity differs from the required Q1 grid"
        i = lines.index("boundary")+1
        if int(lines[i]) != 4*n:
            return "Unexpected boundary segment count"
        expected_edges = Counter((attr, 1, start, end) for k in range(n) for attr, start, end in (
            (1, k, k+1), (2, k*size+n, (k+1)*size+n),
            (3, n*size+k, n*size+k+1), (4, k*size, (k+1)*size)))
        edges = Counter()
        for line in lines[i+1:i+1+4*n]:
            attr, geom, start, end = map(int, line.split())
            edges[attr, geom, min(start, end), max(start, end)] += 1
        if edges != expected_edges:
            return "Boundary tags or segments do not match the requested rectangle"
    except (IndexError, ValueError):
        return "Ill-formed MFEM mesh export"
    return None


def interpolate_fine(values, n):
    """Represent the same Q1 function on a grid with twice as many intervals."""
    c = np.asarray(values).reshape(n+1, n+1)
    fine = np.empty((2*n+1, 2*n+1))
    fine[::2, ::2] = c
    fine[::2, 1::2] = (c[:, :-1] + c[:, 1:])*0.5
    fine[1::2, ::2] = (c[:-1, :] + c[1:, :])*0.5
    fine[1::2, 1::2] = (c[:-1, :-1] + c[:-1, 1:] + c[1:, :-1] + c[1:, 1:])*0.25
    return fine


def neighbor_l2(coarse, fine, n, domain):
    """Integrate |u_fine-u_coarse|^2 on the fine grid by 2x2 Gauss quadrature."""
    d = interpolate_fine(coarse, n) - np.asarray(fine).reshape(2*n+1, 2*n+1)
    q = ((1-1/math.sqrt(3))/2, (1+1/math.sqrt(3))/2)
    a, b, c, e = d[:-1, :-1], d[:-1, 1:], d[1:, :-1], d[1:, 1:]
    sum_sq = 0.0
    for y in q:
        for x in q:
            at_q = (1-y)*((1-x)*a+x*b) + y*((1-x)*c+x*e)
            sum_sq += float(np.sum(at_q*at_q))
    left, right, bottom, top = domain
    return math.sqrt(sum_sq*((right-left)*(top-bottom))/(4*(2*n)**2))


def checked_solve(path, binary, mesh, n, spec, env, model):
    path.mkdir()
    wall = execute([binary, mesh], path, path/"run.log", env=env)
    metrics = json.loads((path/"solver.json").read_text(encoding="utf-8"))
    data = field_values(path/"sol.gf", n)
    issue = mesh_error(path/"used.mesh", n, spec["domain"])
    if model is None:
        checks = independent_check(data, n, spec, average_corners=True)
    elif issue is None:
        checks = model.check(data, n, spec)
    else:
        # An invalid coordinate mapping makes the other comparisons undefined.
        checks = {"boundary_pass": None, "residual_pass": None}
    if metrics["converged"] is not True or metrics["dofs"] != (n+1)**2:
        raise ValueError(f"Expected a converged native solve: {path.name}")
    rejected_by = [name for name, passed in (("domain", issue is None),
                   ("boundary", checks["boundary_pass"]), ("residual", checks["residual_pass"])) if passed is False]
    record = {"n": n, **metrics, **checks, "domain_pass": issue is None,
              "domain_issue": issue, "rejected_by": rejected_by, "solve_wall_s": wall,
              "mesh_sha256": digest(path/"used.mesh"), "field_sha256": digest(path/"sol.gf")}
    write_json(path/"verdict.json", record)
    return data, record


def run(args, out, build_root):
    spec = read_problem(args.problem)
    if "geometry" in spec:
        if isinstance(spec["geometry"], dict) and spec["geometry"].get("type") == "disk":
            from disk_study import run_disk
            return run_disk(args, out, build_root, spec)
        if isinstance(spec["geometry"], dict) and spec["geometry"].get("type") == "perforated_rectangle":
            from hole_study import run_hole
            return run_hole(args, out, build_root, spec)
        from polygon_study import run_polygon
        return run_polygon(args, out, build_root, spec)
    if "boundary" in spec:
        from boundary_study import run_boundary
        return run_boundary(args, out, build_root, spec)
    has_exact = "exact_solution" in spec
    model = None
    if has_exact or any(isinstance(spec.get(key), str) for key in ("diffusion", "source")):
        from manufactured import DiffusionData
        model = DiffusionData(spec)
        spec["derived_data"] = model.data
    programs, mfem_dir, env, versions = toolchain(args.msys2_root)
    if model is not None:
        versions["expression_dependencies"] = {"sympy": version("sympy")}
    out.mkdir()
    replay = out/"replay"
    replay.mkdir()
    for name in ("select_mesh.py", "manufactured.py", "run.py", "CMakeLists.txt", "solve.cpp.in"):
        shutil.copyfile(ROOT/name, replay/name)
    shutil.copyfile(args.problem, out/"problem.md")
    write_json(out/"spec.json", spec)
    write_json(out/"toolchain.json", versions)
    template = (replay/"solve.cpp.in").read_text(encoding="utf-8")
    top = spec["dirichlet"]["top"] if not has_exact else None
    wrong_edges = (None if has_exact else
                   {**spec["dirichlet"], "top": top*0.5 if abs(top)>=0.25 else top+0.125})
    if model is None:
        edits = {"candidate": {}, "bad_source": {"source": 0.0 if spec["source"] else 1.0},
                 "bad_boundary": {"edges": wrong_edges}}
    else:
        coefficients = {"exact_cpp": model.exact_cpp, "source_cpp": model.source_cpp,
                        "diffusion_cpp": model.coefficient_cpp}
        edits = {"candidate": coefficients,
                 "bad_source": {**coefficients, "source_cpp": f"({model.source_cpp}) + 1.0"},
                 "bad_boundary": {**coefficients, "wrong_top": has_exact, "edges": wrong_edges}}
        if model.variable_diffusion:
            edits["bad_coefficient"] = {**coefficients, "diffusion_cpp": f"({model.coefficient_cpp}) + 0.5"}
    for name, edit in edits.items():
        render_solver(out/f"{name}.cpp", template, spec, average_corners=True, **edit)
    bins = build(out, build_root, programs, mfem_dir, env, "solver",
                 [f"-DSOURCE_DIR={out.as_posix()}"])
    records, estimates = [], []
    previous = None
    previous_error = None
    for n in LEVELS:
        mesh = out/f"mesh-{n}.mesh"
        create_mesh(mesh, spec["domain"], n)
        field, record = checked_solve(out/f"grid-{n}", bins/"candidate.exe", mesh, n, spec, env, model)
        if record["rejected_by"]:
            raise ValueError(f"Valid calculation rejected at {n} x {n}: {record['rejected_by']}")
        records.append(record)
        if has_exact:
            error = model.true_l2(interpolate_fine(field, n))
            if not math.isfinite(error):
                raise ValueError(f"Nonfinite true L2 error at {n} x {n}")
            order = (math.log2(previous_error/error) if error and previous_error else None)
            row = {"n": n, "integration_grid_n": 2*n, "true_l2": error,
                   "observed_order": order, "meets_target": error <= spec["target_l2"]}
            estimates.append(row)
            record.update(row)
            write_json(out/f"grid-{n}"/"verdict.json", record)
            print(f"{n} x {n}: true L2 {error:.8g}; observed order {order}", flush=True)
            previous_error = error
        elif previous is not None:
            difference = neighbor_l2(previous, field, n//2, spec["domain"])
            if not math.isfinite(difference):
                raise ValueError(f"Nonfinite L2 grid difference at {n} x {n}")
            estimates.append({"n": n//2, "comparison_n": n, "estimated_l2": difference,
                              "meets_target": difference <= spec["target_l2"]})
            print(f"{n//2} -> {n}: L2 grid difference {difference:.8g}", flush=True)
        previous = field
    selected = next((row for row in estimates if row["meets_target"]), None)

    n = 16
    mesh = out/f"mesh-{n}.mesh"
    left, right, bottom, top = spec["domain"]
    shift = (right-left)/4
    wrong_mesh = out/"wrong-domain.mesh"
    wrong_domain = (left+shift, right+shift, bottom, top)
    if not math.isfinite(wrong_domain[1]):
        wrong_domain = (left+shift, right, bottom, top)
    create_mesh(wrong_mesh, wrong_domain, n)
    negatives = {}
    fault_cases = [
        ("source", "bad_source.exe", mesh, "residual"),
        ("boundary", "bad_boundary.exe", mesh, "boundary"),
        ("domain", "candidate.exe", wrong_mesh, "domain"),
    ]
    if "bad_coefficient" in edits:
        fault_cases.append(("coefficient", "bad_coefficient.exe", mesh, "residual"))
    for key, binary, injected_mesh, expected in fault_cases:
        _, record = checked_solve(out/f"wrong-{key}", bins/binary, injected_mesh, n, spec, env, model)
        if expected not in record["rejected_by"]:
            raise ValueError(f"Wrong {key} was not independently rejected")
        negatives[key] = record

    write_json(out/"results.json",
               {"target_l2": spec["target_l2"],
                "error_measure": "true_l2" if has_exact else "adjacent_grid_l2_estimate",
                "selected": selected, "estimates": estimates,
                "status": "selected" if selected else "target_unresolved_within_grid_budget",
                "levels": records, "negative_controls": negatives})
    lines = ["# Rectangle Poisson grid selection", "", f"Absolute L2 target {spec['target_l2']:.8g}.", ""]
    if not has_exact:
        lines.extend(["Adjacent-grid L2 difference estimate.",
                      "", "| Grid | Finer grid | L2 difference |", "|---:|---:|---:|",
                      *(f"| {r['n']} | {r['comparison_n']} | {r['estimated_l2']:.8g} |" for r in estimates)])
    else:
        lines.extend(["The error integrates the difference from the supplied exact solution.",
                      "", "| Grid | Integration grid | True L2 error | Observed order |",
                      "|---:|---:|---:|---:|"])
        for r in estimates:
            order = "—" if r["observed_order"] is None else f"{r['observed_order']:.4f}"
            lines.append(f"| {r['n']} | {r['integration_grid_n']} | {r['true_l2']:.8g} | {order} |")
    lines.extend(["", f"Selected grid {selected['n'] if selected else 'unresolved within grid budget'}.",
                  "", "Independent fault controls rejected: " + ", ".join(negatives) + "."])
    (out/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out/"SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(out).as_posix()}\n" for p in files),
        encoding="utf-8", newline="\n")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--msys2-root", type=Path, default=Path(os.environ.get("MSYS2_ROOT", "C:/msys64")))
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--boundary-controls", action="store_true",
                        help="run injected boundary faults for a qualification case")
    parser.add_argument("--geometry-controls", action="store_true",
                        help="run injected mesh faults for a nonrectangular qualification case")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("Use native Windows with the MSYS2 UCRT64 toolchain")
    for name in ("problem", "output", "msys2_root"):
        setattr(args, name, getattr(args, name).resolve())
    work = (args.work_root or args.msys2_root.parent/"mfem-ex1-work").resolve()
    if not str(work).isascii():
        parser.error("Choose an ASCII --work-root")
    work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="rect-", dir=work) as directory:
        stage = Path(directory)
        try:
            selected = run(args, stage/"archive", stage/"build")
        finally:
            if (stage/"archive").is_dir():
                shutil.copytree(stage/"archive", args.output, dirs_exist_ok=True)
    print(args.output/"results.json")
    return 0 if selected else 2


if __name__ == "__main__":
    raise SystemExit(main())
