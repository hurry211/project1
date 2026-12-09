"""Independent Q1 boundary checks and the MFEM boundary study."""
from importlib.metadata import version
import json
import math
import shutil

import numpy as np
import sympy as sp

from manufactured import DiffusionData, X, Y, _cpp, evaluate, expression, gauss
from run import ROOT, SIDES, build, create_mesh, digest, execute, field_values, toolchain, write_json
from select_mesh import LEVELS, interpolate_fine, mesh_error, neighbor_l2


class BoundaryRejection(ValueError):
    def __init__(self, status, message, **details):
        super().__init__(message)
        self.status = status
        self.details = details


class BoundaryData(DiffusionData):
    """Keep prescribed traces and natural weak terms available to the verifier."""

    def __init__(self, spec):
        super().__init__(spec)
        edges = spec["boundary"]
        if not isinstance(edges, dict) or set(edges) != set(SIDES):
            raise ValueError("Specify exactly bottom, right, top and left boundary conditions")
        xmin, xmax, ymin, ymax = self.domain
        coordinates = ((Y, ymin), (X, xmax), (Y, ymax), (X, xmin))
        derivatives = ((Y, -1), (X, 1), (Y, 1), (X, -1))
        self.types, self.rhs, self.rhs_expressions = {}, {}, {}
        self.beta, self.beta_expressions = {}, {}
        for side, (axis, fixed), (direction, sign) in zip(SIDES, coordinates, derivatives):
            edge = edges[side]
            if not isinstance(edge, dict) or edge.get("type") not in ("dirichlet", "neumann", "robin"):
                raise ValueError(f"{side}: expected boundary type dirichlet, neumann or robin")
            kind = edge["type"]
            expected = {"type"} if self.exact is not None else {"type", "value"}
            if kind == "robin":
                expected.add("beta")
            if set(edge) != expected:
                raise ValueError(f"{side}: expected fields {sorted(expected)}")
            self.types[side] = kind
            beta = boundary_expression(edge["beta"], side).subs(axis, expression(fixed)) if kind == "robin" else sp.S.Zero
            self.beta_expressions[side] = beta
            self.beta[side] = sp.lambdify((X, Y), beta, "numpy")
            if self.exact is None:
                value = boundary_expression(edge["value"], side)
            elif kind == "dirichlet":
                value = self.exact_expression
            else:
                value = sign*self.coefficient_expression*sp.diff(self.exact_expression, direction) + beta*self.exact_expression
            value = value.subs(axis, expression(fixed))
            self.rhs_expressions[side] = value
            self.rhs[side] = sp.lambdify((X, Y), value, "numpy")
        self.zero_mean = all(kind == "neumann" for kind in self.types.values())
        if not self.zero_mean and "dirichlet" not in self.types.values():
            robin_weight = math.fsum(self.edge_integral(side, self.beta[side], 64)[0] for side in SIDES)
            if robin_weight <= 0:
                raise ValueError("Robin conditions without Dirichlet edges require positive total beta")
        self.dirichlet_data(1)
        self.data.pop("dirichlet", None)
        self.data["boundary"] = {side: {"type": self.types[side], "value": str(self.rhs_expressions[side])}
                                 for side in SIDES}
        for side in SIDES:
            if self.types[side] == "robin":
                self.data["boundary"][side]["beta"] = str(self.beta_expressions[side])
        self.reference_mean = 0.0
        if self.zero_mean:
            self.data["solution_gauge"] = "zero domain mean"
            self.data["compatibility"] = self.check_compatibility()
            if self.exact is not None:
                self.reference_mean = self.exact_mean(64)
                self.data["exact_mean_removed"] = self.reference_mean

    def points(self, side, coordinate):
        xmin, xmax, ymin, ymax = self.domain
        if side == "bottom":
            return xmin + (xmax-xmin)*coordinate, ymin
        if side == "top":
            return xmin + (xmax-xmin)*coordinate, ymax
        if side == "right":
            return xmax, ymin + (ymax-ymin)*coordinate
        return xmin, ymin + (ymax-ymin)*coordinate

    @staticmethod
    def trace(field, side):
        if side == "bottom":
            return field[0, :]
        if side == "top":
            return field[-1, :]
        if side == "right":
            return field[:, -1]
        return field[:, 0]

    def dirichlet_data(self, n):
        mask = np.zeros((n+1, n+1), dtype=bool)
        fixed = np.zeros(mask.shape)
        t = np.linspace(0, 1, n+1)
        for side in SIDES:
            if self.types[side] != "dirichlet":
                continue
            prescribed = np.broadcast_to(evaluate(self.rhs[side], *self.points(side, t)), t.shape)
            have = self.trace(mask, side)
            values = self.trace(fixed, side)
            conflict = have & (abs(values-prescribed) > 1e-12)
            if np.any(conflict):
                i = np.flatnonzero(conflict)[0]
                raise BoundaryRejection(
                    "conflicting_dirichlet_corner", f"Conflicting Dirichlet corner values on {side}",
                    coordinates=[float(v) for v in self.points(side, t[i])],
                    existing_value=float(values[i]), proposed_value=float(prescribed[i]))
            values[~have] = prescribed[~have]
            have[:] = True
        return mask, fixed

    def edge_integral(self, side, field, n):
        xmin, xmax, ymin, ymax = self.domain
        length = xmax-xmin if side in ("bottom", "top") else ymax-ymin
        points, weights = gauss(10)
        subtotal, magnitude = 0.0, 0.0
        for q, w in zip(points, weights):
            coordinates = (np.arange(n)+q)/n
            values = np.broadcast_to(evaluate(field, *self.points(side, coordinates)), coordinates.shape)
            subtotal += w*float(np.sum(values))
            magnitude += w*float(np.sum(abs(values)))
        return length/n*subtotal, length/n*magnitude

    def check_compatibility(self):
        n = 64
        volume = float(self.load_vector(n).sum())
        edge = {side: self.edge_integral(side, self.rhs[side], n) for side in SIDES}
        balance = math.fsum([volume, *(v[0] for v in edge.values())])
        scale = float(self.load_vector(n, absolute=True).sum()) + math.fsum(v[1] for v in edge.values())
        tolerance = 2e-10*scale + 2e-14
        evidence = {"volume_source_integral": volume, "outward_flux_integrals": {s: v[0] for s, v in edge.items()},
                    "sum": balance, "absolute_tolerance": tolerance, "subdivisions_per_axis": n}
        if abs(balance) > tolerance:
            raise BoundaryRejection("incompatible_pure_neumann",
                                    f"Pure Neumann compatibility failed: integral(f) + integral(g_N) = {balance:.8g}",
                                    compatibility=evidence)
        return evidence

    def exact_mean(self, n):
        xmin, xmax, ymin, ymax = self.domain
        points, weights = gauss(10)
        indices = np.arange(n)
        total = 0.0
        for q, wq in zip(points, weights):
            y = ymin + (ymax-ymin)*(indices[:, None]+q)/n
            for p, wp in zip(points, weights):
                x = xmin + (xmax-xmin)*(indices[None, :]+p)/n
                values = np.broadcast_to(evaluate(self.exact, x, y), (n, n))
                total += wq*wp*float(np.sum(values))
        return total/(n*n)

    def natural_terms(self, u):
        """Independently integrate boundary loads and the strong flux discrepancy."""
        n = u.shape[0]-1
        xmin, xmax, ymin, ymax = self.domain
        dx, dy = (xmax-xmin)/n, (ymax-ymin)/n
        loads, robin_action = np.zeros_like(u), np.zeros_like(u)
        mismatch = {}
        points, weights = gauss(10)
        for side, derivative in zip(SIDES, ((u[0]-u[1])/dy, (u[:, -1]-u[:, -2])/dx,
                                            (u[-1]-u[-2])/dy, (u[:, 0]-u[:, 1])/dx)):
            if self.types[side] == "dirichlet":
                continue
            edge_load = self.trace(loads, side)
            edge_action = self.trace(robin_action, side)
            trace = self.trace(u, side)
            dl = dx if side in ("bottom", "top") else dy
            squared = 0.0
            for q, w in zip(points, weights):
                x, y = self.points(side, (np.arange(n)+q)/n)
                prescribed = evaluate(self.rhs[side], x, y)
                coefficient = evaluate(self.coefficient, x, y)
                beta = evaluate(self.beta[side], x, y)
                if np.any(coefficient <= 0) or np.any(beta < 0):
                    raise ValueError(f"{side}: diffusion must be positive and Robin beta nonnegative at quadrature points")
                flux = coefficient*((1-q)*derivative[:-1]+q*derivative[1:])
                robin = beta*((1-q)*trace[:-1]+q*trace[1:])
                squared += dl*w*float(np.sum((flux+robin-prescribed)**2))
                edge_load[:-1] += dl*w*(1-q)*prescribed
                edge_load[1:] += dl*w*q*prescribed
                edge_action[:-1] += dl*w*(1-q)*robin
                edge_action[1:] += dl*w*q*robin
            mismatch[side] = math.sqrt(squared)
        return loads, robin_action, mismatch

    def check_boundary(self, values, n, spec):
        u = np.asarray(values).reshape(n+1, n+1)
        mask, fixed = self.dirichlet_data(n)
        matrix, coefficient_range = self.element_stiffness(n)
        act = lambda v: self.apply_elements(matrix, v, interior_only=False)
        natural, robin, mismatch = self.natural_terms(u)
        _, fixed_robin, _ = self.natural_terms(fixed)
        load = self.load_vector(n) + natural
        residual = act(u) + robin - load
        scale = float(np.linalg.norm((load-act(fixed)-fixed_robin)[~mask])) or 1.0
        relative = float(np.linalg.norm(residual[~mask]))/scale
        dirichlet = {side: float(np.max(abs(self.trace(u-fixed, side))))
                     for side in SIDES if self.types[side] == "dirichlet"}
        weak = {}
        for side in mismatch:
            free = ~self.trace(mask, side)
            weak[side] = float(np.linalg.norm(self.trace(residual, side)[free]))/scale
        result = {"dirichlet_max_abs_by_side": dirichlet,
                "natural_strong_l2_by_side": mismatch, "natural_weak_relative_by_side": weak,
                "dirichlet_pass": max(dirichlet.values(), default=0) <= spec["boundary_abs_tol"],
                "natural_weak_pass": max(weak.values(), default=0) <= spec["discrete_residual_rel_tol"],
                "strong_boundary_target_met": max(mismatch.values(), default=0) <= spec["target_boundary_l2"],
                "discrete_relative_residual": relative,
                "residual_pass": relative <= spec["discrete_residual_rel_tol"],
                "coefficient_quadrature_range": coefficient_range}
        if self.zero_mean:
            mean = float(np.mean((u[:-1, :-1]+u[:-1, 1:]+u[1:, :-1]+u[1:, 1:])*0.25))
            result.update(domain_mean=mean, mean_pass=abs(mean) <= 1e-12*max(1, float(np.max(abs(u)))))
        return result


def boundary_expression(value, side):
    if type(value) in (int, float) and math.isfinite(value):
        return expression(value)
    if isinstance(value, str) and value.strip():
        return expression(value)
    raise ValueError(f"{side}: expected finite number or expression")


def render_candidate(source, model, *, sides=SIDES, cell_geometry="SQUARE"):
    kinds = {"dirichlet": "D", "neumann": "N", "robin": "R"}
    def coefficients(data):
        return ", ".join(f"[](const Vector &p) -> double {{ return {_cpp(data[side])}; }}" for side in sides)

    subs = {"DIFFUSION": _cpp(model.coefficient_expression), "SOURCE": model.source_cpp,
            "KINDS": ", ".join(kinds[model.types[s]] for s in sides),
            "SIDE_COUNT": str(len(sides)), "CELL_GEOMETRY": cell_geometry,
            "TRACE_LOAD": str(int(getattr(model, "trace_load", False))),
            "FLUXES": coefficients(getattr(model, "flux_expressions", model.rhs_expressions)),
            "VALUES": coefficients(model.rhs_expressions), "BETAS": coefficients(model.beta_expressions)}
    for key, value in subs.items():
        source = source.replace(f"@{key}@", value)
    return source


def checked_boundary(out, binary, mesh, n, spec, model, env, fault=None):
    out.mkdir()
    command = [binary, mesh] + ([fault] if fault else [])
    wall = execute(command, out, out/"run.log", env=env)
    metrics = json.loads((out/"solver.json").read_text(encoding="utf-8"))
    if not metrics["converged"] or metrics["dofs"] != (n+1)**2:
        raise ValueError(f"{out.name}: expected a converged Q1 solve")
    values = field_values(out/"sol.gf", n)
    issue = mesh_error(out/"used.mesh", n, spec["domain"])
    checks = {} if issue else model.check_boundary(values, n, spec)
    criteria = {"domain": issue is None, **{key: checks[key+"_pass"]
                for key in ("dirichlet", "natural_weak", "residual", "mean") if key+"_pass" in checks}}
    record = {"n": n, **metrics, **checks, "domain_issue": issue,
              "rejected_by": [key for key, passed in criteria.items() if not passed],
              "solve_wall_s": wall, "mesh_sha256": digest(out/"used.mesh"),
              "field_sha256": digest(out/"sol.gf")}
    write_json(out/"verdict.json", record)
    return values, record


def run_boundary(args, out, build_root, spec):
    out.mkdir()
    replay = out/"replay"
    replay.mkdir()
    for name in ("select_mesh.py", "boundary_study.py", "manufactured.py", "run.py",
                 "CMakeLists.txt", "boundary_solver.cpp.in"):
        shutil.copyfile(ROOT/name, replay/name)
    shutil.copyfile(args.problem, out/"problem.md")
    try:
        model = BoundaryData(spec)
    except BoundaryRejection as error:
        write_json(out/"spec.json", spec)
        write_json(out/"results.json", {"status": error.status, "selected": None,
                                        "reason": str(error), **error.details})
        (out/"summary.md").write_text(f"# Boundary specification rejected\n\n{error}\n", encoding="utf-8")
        hash_archive(out)
        print(error, flush=True)
        return None
    write_json(out/"spec.json", {**spec, "derived_data": model.data})
    programs, mfem_dir, env, versions = toolchain(args.msys2_root)
    versions["expression_dependencies"] = {"sympy": version("sympy")}
    write_json(out/"toolchain.json", versions)
    source = render_candidate((replay/"boundary_solver.cpp.in").read_text(encoding="utf-8-sig"), model)
    (out/"candidate.cpp").write_text(source, encoding="utf-8")
    binary = build(out, build_root, programs, mfem_dir, env, "solver",
                   ["-DBOUNDARY_STUDY=ON", f"-DSOURCE_DIR={out.as_posix()}"])/"candidate.exe"
    levels, estimates = [], []
    previous_field = previous_record = previous_error = None
    exact = model.exact is not None
    for n in LEVELS:
        mesh = out/f"mesh-{n}.mesh"
        create_mesh(mesh, spec["domain"], n)
        path = out/f"grid-{n}"
        field, row = checked_boundary(path, binary, mesh, n, spec, model, env)
        if row["rejected_by"]:
            raise ValueError(f"{n} x {n}: independent checks failed: {row['rejected_by']}")
        levels.append(row)
        if exact:
            error = model.true_l2(interpolate_fine(field, n), reference_mean=model.reference_mean)
            order = math.log2(previous_error/error) if previous_error and error else None
            estimate = {"n": n, "true_l2": error, "observed_order": order,
                        "meets_target": error <= spec["target_l2"] and row["strong_boundary_target_met"]}
            row.update(estimate)
            write_json(path/"verdict.json", row)
            estimates.append(estimate)
            previous_error = error
            print(f"{n} x {n}: true L2 {error:.8g}, order {order}, boundary {row['natural_strong_l2_by_side']}", flush=True)
        elif previous_field is not None:
            error = neighbor_l2(previous_field, field, n//2, spec["domain"])
            estimates.append({"n": n//2, "comparison_n": n, "estimated_l2": error,
                              "meets_target": error <= spec["target_l2"] and previous_record["strong_boundary_target_met"]})
        previous_field, previous_record = field, row

    negatives = {}
    if args.boundary_controls:
        faults = []
        if "neumann" in model.types.values() and not model.zero_mean:
            faults.extend(("neumann_flux", "outward_normal", "boundary_type"))
        if "robin" in model.types.values():
            faults.extend(("robin_coefficient", "robin_sign"))
        for fault in faults:
            _, record = checked_boundary(out/f"wrong-{fault}", binary, out/"mesh-16.mesh", 16,
                                         spec, model, env, fault=fault)
            if "natural_weak" not in record["rejected_by"]:
                raise ValueError(f"Undetected boundary fault: {fault}")
            negatives[fault] = record

    selected = next((row for row in estimates if row["meets_target"]), None)
    if selected is not None and not exact:
        try:
            import sys
            repo_root = ROOT.parents[1]
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            from sciagent.blind_protocol import generate_cfac_certificate_for_run
            for cand in [row for row in estimates if row["meets_target"] and int(row["n"]) <= 32]:
                cert_path = generate_cfac_certificate_for_run(out, spec, int(cand["n"]))
                if cert_path is None:
                    break
                cert_obj = json.loads(cert_path.read_text(encoding="utf-8"))
                q1_up = cert_obj.get("q1_total_l2_upper")
                if q1_up is not None and float(q1_up) <= float(spec["target_l2"]):
                    selected = cand
                    break
        except Exception as exc:
            print(f"CFAC certificate generation skipped: {exc}", flush=True)
    accuracy_evidence = "measured_against_analytic_solution" if exact else "grid_difference_estimate_only"
    write_json(out/"results.json", {"selected": selected, "levels": levels, "estimates": estimates,
               "target_l2": spec["target_l2"], "target_boundary_l2": spec["target_boundary_l2"],
               "error_measure": "true_l2" if exact else "adjacent_grid_l2_estimate",
               "accuracy_evidence": accuracy_evidence,
               "negative_controls": negatives,
               "status": "selected" if selected else "target_unresolved_within_grid_budget"})
    key = "true_l2" if exact else "estimated_l2"
    lines = ["# Rectangular Q1 boundary study", "",
             f"Field measurement: {key}. Boundary threshold: {spec['target_boundary_l2']:.8g}.", "",
             "| Grid | L2 field error | Observed order | Max natural boundary L2 |",
             "|---:|---:|---:|---:|"]
    for item, row in zip(estimates, levels):
        order = item.get("observed_order")
        strong = max(row["natural_strong_l2_by_side"].values(), default=0)
        lines.append(f"| {item['n']} | {item[key]:.8g} | {order if order is not None else '-'} | {strong:.8g} |")
    lines.extend(["", f"Selected grid: {selected['n'] if selected else 'unresolved'}.",
                  "", "Rejected controls: " + ", ".join(negatives) + "."])
    if not exact:
        lines.extend(["", "Grid selection uses an adjacent-grid estimate. The continuous L2 target remains uncertified."])
    (out/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    hash_archive(out)
    return selected


def hash_archive(out):
    entries = sorted(p for p in out.rglob("*") if p.is_file())
    (out/"SHA256SUMS").write_text(
        "".join(f"{digest(p)}  {p.relative_to(out).as_posix()}\n" for p in entries),
        encoding="utf-8", newline="\n")


