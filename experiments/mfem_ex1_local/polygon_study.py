"""MFEM manufactured study and independent P1 verification for the L domain."""
from importlib.metadata import version
import json
import math
import shutil

import numpy as np
import sympy as sp

from boundary_study import hash_archive, render_candidate, boundary_expression
from l_mesh import SIDES, NORMALS, check_l, check_refinement, cross, generate_l, read_mesh, write_mesh
from manufactured import DiffusionData, X, Y, evaluate, gauss
from run import ROOT, build, digest, execute, scalar_p1_values, toolchain, write_json
from select_mesh import LEVELS


FAULTS = ("translated_domain", "reversed_notch", "wrong_boundary_tag", "inconsistent_refinement")


class LData(DiffusionData):
    """Symbolic source and six independent boundary laws on the L geometry."""

    def __init__(self, spec):
        if spec["geometry"] != {"type": "l_shape", "cutout": "upper_right_quadrant"}:
            raise ValueError("L geometry requires type l_shape and cutout upper_right_quadrant")
        super().__init__(spec)
        edges = spec["boundary"]
        if not isinstance(edges, dict) or set(edges) != set(SIDES):
            raise ValueError(f"Assign a boundary law to exactly these six sides: {', '.join(SIDES)}")
        self.types, self.rhs_expressions, self.beta_expressions = {}, {}, {}
        self.rhs, self.beta = {}, {}
        for side, (nx, ny) in zip(SIDES, NORMALS):
            boundary = edges[side]
            if not isinstance(boundary, dict) or boundary.get("type") not in ("dirichlet", "neumann", "robin"):
                raise ValueError(f"{side}: expected a Dirichlet, Neumann or Robin boundary")
            kind = boundary["type"]
            keys = {"type", "beta"} if kind == "robin" else {"type"}
            if set(boundary) != keys:
                raise ValueError(f"{side}: expected fields {sorted(keys)} for manufactured data")
            beta = boundary_expression(boundary["beta"], side) if kind == "robin" else sp.S.Zero
            exact = self.exact_expression
            flux = self.coefficient_expression*(nx*sp.diff(exact, X)+ny*sp.diff(exact, Y))
            rhs = exact if kind == "dirichlet" else flux+beta*exact
            self.types[side] = kind
            self.rhs_expressions[side], self.beta_expressions[side] = rhs, beta
            self.rhs[side] = sp.lambdify((X, Y), rhs, "numpy")
            self.beta[side] = sp.lambdify((X, Y), beta, "numpy")
        if "dirichlet" not in self.types.values():
            raise ValueError("The L manufactured study requires at least one Dirichlet side")
        self.data.pop("dirichlet", None)
        self.data.pop("true_l2_rule", None)
        self.data.update(
            boundary={side: {"attribute": tag, "type": self.types[side], "value": str(self.rhs_expressions[side]),
                             "outward_normal": normal,
                             **({"beta": str(self.beta_expressions[side])} if self.types[side] == "robin" else {})}
                      for tag, (side, normal) in enumerate(zip(SIDES, NORMALS), 1)},
            solver_load_rule="MFEM triangle rule of order 15",
            solver_diffusion_rule="MFEM triangle rule of order 15",
            solver_boundary_rule="MFEM segment rule of order 15",
            validation_load_rule="10x10 Gauss with Duffy mapping on each triangle",
            validation_diffusion_rule="10x10 Gauss with Duffy mapping on each triangle",
            validation_boundary_rule="10-point Gauss per straight segment",
            true_l2_rule="10x10 Gauss with Duffy mapping on each triangle")

    def volume_terms(self, mesh, u):
        nodes = mesh.vertices[mesh.cells]
        d1, d2 = nodes[:, 1]-nodes[:, 0], nodes[:, 2]-nodes[:, 0]
        det = cross(d1, d2)
        gx = np.stack((d1[:, 1]-d2[:, 1], d2[:, 1], -d1[:, 1]), axis=1)/det[:, None]
        gy = np.stack((d2[:, 0]-d1[:, 0], -d2[:, 0], d1[:, 0]), axis=1)/det[:, None]
        gradients = np.stack((gx, gy), axis=2)
        shape_values = u[mesh.cells]
        points, weights = gauss(10)
        load = np.zeros_like(shape_values)
        coefficient_integral = np.zeros_like(det)
        squared_l2 = 0.0
        coefficient_min, coefficient_max = math.inf, -math.inf
        for r, wr in zip(points, weights):
            for s, ws in zip(points, weights):
                barycentric = np.array(((1-r)*(1-s), r, (1-r)*s))
                point = np.einsum("ijk,j->ik", nodes, barycentric)
                x, y = point.T
                measure = wr*ws*(1-r)*det
                coefficient = evaluate(self.coefficient, x, y)
                coefficient_min = min(coefficient_min, float(coefficient.min()))
                coefficient_max = max(coefficient_max, float(coefficient.max()))
                if coefficient_min <= 0:
                    raise ValueError("Diffusion must be positive at independent volume quadrature points")
                coefficient_integral += measure*coefficient
                load += (measure*evaluate(self.source, x, y))[:, None]*barycentric
                difference = np.einsum("ij,j->i", shape_values, barycentric)-evaluate(self.exact, x, y)
                squared_l2 += float(np.sum(measure*difference**2))
        return gradients, load, coefficient_integral, math.sqrt(squared_l2), [coefficient_min, coefficient_max]

    def boundary_terms(self, mesh, checked, u, field_grad, boundary_tol):
        load, robin, fixed = (np.zeros_like(u) for _ in range(3))
        essential = np.zeros(u.size, dtype=bool)
        strong, prescribed_errors = {}, {}
        points, weights = gauss(10)
        for tag, side in enumerate(SIDES, 1):
            include = mesh.boundary[:, 0] == tag
            edges = mesh.boundary[include, 1:]
            nodes = mesh.vertices[edges]
            if self.types[side] == "dirichlet":
                dofs = np.unique(edges)
                value = evaluate(self.rhs[side], *mesh.vertices[dofs].T)
                essential[dofs] = True
                fixed[dofs] = value
                prescribed_errors[side] = float(np.max(abs(u[dofs]-value)))
                continue
            flux_gradient = np.einsum("ij,ij->i", field_grad[checked.boundary_owner[include]],
                                      checked.outward_normals[include])
            length = np.linalg.norm(nodes[:, 1]-nodes[:, 0], axis=1)
            values = u[edges]
            squared = 0.0
            for q, weight in zip(points, weights):
                x, y = ((1-q)*nodes[:, 0]+q*nodes[:, 1]).T
                rhs = evaluate(self.rhs[side], x, y)
                beta = evaluate(self.beta[side], x, y)
                diffusion = evaluate(self.coefficient, x, y)
                if np.any(beta < 0) or np.any(diffusion <= 0):
                    raise ValueError(f"{side}: require nonnegative beta and positive diffusion")
                action = beta*((1-q)*values[:, 0]+q*values[:, 1])
                squared += float(np.sum(weight*length*(diffusion*flux_gradient+action-rhs)**2))
                for end, shape in enumerate((1-q, q)):
                    np.add.at(load, edges[:, end], weight*length*shape*rhs)
                    np.add.at(robin, edges[:, end], weight*length*shape*action)
            strong[side] = math.sqrt(squared)
        return {
            "dirichlet_max_abs_by_side": prescribed_errors,
            "natural_strong_l2_by_side": strong,
            "natural_strong_target_met": max(strong.values(), default=0) <= boundary_tol,
        }, load, robin, essential, fixed

    def verify(self, mesh, checked, u, spec):
        gradients, loads, weighted_a, error, coefficient_range = self.volume_terms(mesh, u)

        def scatter(local):
            return np.bincount(mesh.cells.ravel(), weights=local.ravel(), minlength=u.size)

        field_grad = np.einsum("ij,ijk->ik", u[mesh.cells], gradients)
        boundary, natural, robin, essential, fixed = self.boundary_terms(
            mesh, checked, u, field_grad, spec["target_boundary_l2"])
        act = lambda grad: scatter(weighted_a[:, None]*np.einsum("ik,ijk->ij", grad, gradients))
        load = scatter(loads)+natural
        fixed_grad = np.einsum("ij,ijk->ik", fixed[mesh.cells], gradients)
        _, _, fixed_robin, _, _ = self.boundary_terms(mesh, checked, fixed, fixed_grad, spec["target_boundary_l2"])
        residual = act(field_grad)+robin-load
        constrained_rhs = load-act(fixed_grad)-fixed_robin
        denom = float(np.linalg.norm(constrained_rhs[~essential])) or 1.0
        rel = float(np.linalg.norm(residual[~essential]))/denom
        weak = {}
        for tag, side in enumerate(SIDES, 1):
            if self.types[side] != "dirichlet":
                dofs = np.unique(mesh.boundary[mesh.boundary[:, 0] == tag, 1:])
                weak[side] = float(np.linalg.norm(residual[dofs[~essential[dofs]]]))/denom
        return {
            **boundary, "natural_weak_relative_by_side": weak, "true_l2": error,
            "coefficient_quadrature_range": coefficient_range,
            "dirichlet_pass": max(boundary["dirichlet_max_abs_by_side"].values()) <= spec["boundary_abs_tol"],
            "natural_weak_pass": max(weak.values(), default=0) <= spec["discrete_residual_rel_tol"],
            "discrete_relative_residual": rel, "residual_pass": rel <= spec["discrete_residual_rel_tol"],
        }


def checked_solve(path, binary, mesh_path, n, spec, model, env):
    path.mkdir()
    wall = execute([binary, mesh_path], path, path/"run.log", env=env)
    stats = json.loads((path/"solver.json").read_text(encoding="utf-8"))
    mesh = read_mesh(path/"used.mesh")
    if not stats["converged"] or stats["dofs"] != len(mesh.vertices):
        raise ValueError(f"{path.name}: expected a converged P1 solve")
    u = np.asarray(scalar_p1_values(path/"sol.gf", len(mesh.vertices)))
    record = {"n": n, **stats, "solve_wall_s": wall,
              "mesh_sha256": digest(path/"used.mesh"), "field_sha256": digest(path/"sol.gf")}
    try:
        geom = check_l(mesh, spec["domain"], n)
    except ValueError as exc:
        record.update(geometry_issue=str(exc), rejected_by=["geometry"])
    else:
        record.update(geometry=geom.evidence, **model.verify(mesh, geom, u, spec))
        record["rejected_by"] = [test for test in ("dirichlet", "natural_weak", "residual")
                                 if not record[test+"_pass"]]
    write_json(path/"verdict.json", record)
    return record


def run_polygon(args, out, build_root, spec):
    out.mkdir()
    replay = out/"replay"
    replay.mkdir()
    for name in ("select_mesh.py", "polygon_study.py", "l_mesh.py", "boundary_study.py",
                 "manufactured.py", "run.py", "CMakeLists.txt", "boundary_solver.cpp.in"):
        shutil.copyfile(ROOT/name, replay/name)
    shutil.copyfile(args.problem, out/"problem.md")
    try:
        model = LData(spec)
        seed = generate_l(spec["domain"], LEVELS[0])
        seed_geometry = check_l(seed, spec["domain"], LEVELS[0])
        model.verify(seed, seed_geometry, np.zeros(len(seed.vertices)), spec)
    except (ValueError, NotImplementedError) as error:
        write_json(out/"spec.json", spec)
        write_json(out/"results.json", {"status": "invalid_polygon_spec", "selected": None, "reason": str(error)})
        hash_archive(out)
        print(error, flush=True)
        return None
    write_json(out/"spec.json", {**spec, "derived_data": model.data})
    programs, mfem_dir, env, versions = toolchain(args.msys2_root)
    versions["expression_dependencies"] = {"sympy": version("sympy")}
    write_json(out/"toolchain.json", versions)
    template = (replay/"boundary_solver.cpp.in").read_text(encoding="utf-8-sig")
    source = render_candidate(template, model, sides=SIDES, cell_geometry="TRIANGLE")
    (out/"candidate.cpp").write_text(source, encoding="utf-8")
    binary = build(out, build_root, programs, mfem_dir, env, "solver",
                   ["-DBOUNDARY_STUDY=ON", f"-DSOURCE_DIR={out.as_posix()}"])/"candidate.exe"

    levels, estimates = [], []
    previous = previous_mesh = None
    for n in LEVELS:
        mesh = out/f"mesh-{n}.mesh"
        write_mesh(mesh, generate_l(spec["domain"], n))
        path = out/f"grid-{n}"
        record = checked_solve(path, binary, mesh, n, spec, model, env)
        if record["rejected_by"]:
            raise ValueError(f"{n} x {n}: rejected by {record['rejected_by']}: {record.get('geometry_issue', '')}")
        error = record["true_l2"]
        order = math.log2(previous/error) if previous and error else None
        if not math.isfinite(error):
            raise ValueError(f"{n} x {n}: nonfinite true L2 error")
        exported = read_mesh(path/"used.mesh")
        if previous_mesh is not None:
            record["verified_coarse_edges"] = check_refinement(previous_mesh, exported, spec["domain"], n)
        previous_mesh = exported
        row = {"n": n, "dofs": record["dofs"], "true_l2": error, "observed_order": order,
               "meets_target": error <= spec["target_l2"] and record["natural_strong_target_met"]}
        previous = error
        record.update(row)
        write_json(path/"verdict.json", record)
        levels.append(record)
        estimates.append(row)
        print(f"{n} x {n}: true L2 {error:.8g}; order {order}; boundary {record['natural_strong_l2_by_side']}", flush=True)

    negative = {}
    if args.geometry_controls:
        for fault in FAULTS:
            mesh = out/f"wrong-{fault}.mesh"
            n = 8 if fault == "inconsistent_refinement" else 16
            write_mesh(mesh, generate_l(spec["domain"], n, fault))
            record = checked_solve(out/f"wrong-{fault}", binary, mesh, 16, spec, model, env)
            if record["rejected_by"] != ["geometry"]:
                raise ValueError(f"Undetected mesh fault: {fault}")
            negative[fault] = record

    selected = next((row for row in estimates if row["meets_target"]), None)
    write_json(out/"results.json", {
        "status": "selected" if selected else "target_unresolved_within_grid_budget",
        "error_measure": "true_l2", "target_l2": spec["target_l2"], "target_boundary_l2": spec["target_boundary_l2"],
        "selected": selected, "levels": levels, "estimates": estimates, "negative_controls": negative})
    lines = ["# L-shaped domain manufactured study", "",
             "| Grid | DOFs | True L2 error | Observed order | Max natural boundary L2 |",
             "|---:|---:|---:|---:|---:|"]
    for row in levels:
        error, order = row["true_l2"], row["observed_order"]
        boundary = max(row["natural_strong_l2_by_side"].values(), default=0)
        order_text = f"{order:.4f}" if order is not None else "—"
        lines.append(f"| {row['n']} | {row['dofs']} | {error:.8g} | {order_text} | {boundary:.8g} |")
    lines.extend(["", f"Selected grid {selected['n'] if selected else 'unresolved'}.",
                  f"Geometry: area {levels[0]['geometry']['area']:.8g}, one boundary component, six corners.",
                  "The notch corner has a 270-degree interior angle.", "",
                  "Each consecutive pair of exported meshes passed the nested half-edge check.", "",
                  "Independently rejected geometry controls: " + (", ".join(negative) or "none requested") + "."])
    (out/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    hash_archive(out)
    return selected

