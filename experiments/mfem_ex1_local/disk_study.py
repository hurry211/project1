"""Curved disk Poisson runs and independent physical and exact-domain integration."""

from importlib.metadata import version
import json
import math
import shutil

import numpy as np
import sympy as sp

from boundary_study import boundary_expression, hash_archive, render_candidate
from disk_mesh import (
    ARCS,
    EDGE_VERTICES,
    REFERENCE_GRAD,
    check_disk,
    read_curved_mesh,
    sector_mesh,
    write_curved_mesh,
)
from manufactured import DiffusionData, X, Y, evaluate, expression, gauss
from run import ROOT, build, digest, execute, scalar_p1_values, toolchain, write_json
from select_mesh import LEVELS


def physical_gradients(jac):
    """Transform the three constant reference gradients using each physical Jacobian."""
    dx, dy = jac[:, 0, :], jac[:, 1, :]
    det = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
    if not np.isfinite(det).all() or np.any(det <= 0):
        raise ValueError("A curved triangle has a nonpositive Jacobian")
    gx = (
        dy[:, 1, None] * REFERENCE_GRAD[:, 0] - dy[:, 0, None] * REFERENCE_GRAD[:, 1]
    ) / det[:, None]
    gy = (
        -dx[:, 1, None] * REFERENCE_GRAD[:, 0] + dx[:, 0, None] * REFERENCE_GRAD[:, 1]
    ) / det[:, None]
    return det, np.stack((gx, gy), axis=2)


class DiskData(DiffusionData):
    levels = LEVELS
    sides = ARCS

    def mesh(self, n, fault=None):
        return sector_mesh(self.center, self.radius, n, fault)

    def geometry(self, mesh, mids, n):
        return check_disk(mesh, mids, self.center, self.radius, n)

    @property
    def exact_area(self):
        return math.pi * self.radius**2

    def __init__(self, spec):
        super().__init__(spec)
        geometry = spec["geometry"]
        self.center = np.asarray(geometry["center"], dtype=float)
        self.radius = geometry["radius"]
        edges = spec["boundary"]
        if not isinstance(edges, dict) or set(edges) != set(ARCS):
            raise ValueError(
                "Assign exactly the northeast, northwest, southwest and southeast arcs"
            )
        self.types, self.rhs_expressions, self.beta_expressions = {}, {}, {}
        self.rhs, self.beta = {}, {}
        x, y = (
            X - expression(geometry["center"][0]),
            Y - expression(geometry["center"][1]),
        )
        norm = sp.sqrt(x * x + y * y)
        exact = self.exact_expression
        flux = (
            self.coefficient_expression
            * (x * sp.diff(exact, X) + y * sp.diff(exact, Y))
            / norm
        )
        for side in ARCS:
            edge = edges[side]
            if not isinstance(edge, dict) or edge.get("type") not in (
                "dirichlet",
                "neumann",
                "robin",
            ):
                raise ValueError(f"{side}: specify a Dirichlet, Neumann or Robin law")
            kind = edge["type"]
            expected = {"type", "beta"} if kind == "robin" else {"type"}
            if set(edge) != expected:
                raise ValueError(f"{side}: expected fields {sorted(expected)}")
            beta = (
                boundary_expression(edge["beta"], side)
                if kind == "robin"
                else sp.S.Zero
            )
            rhs = exact if kind == "dirichlet" else flux + beta * exact
            self.types[side] = kind
            self.beta_expressions[side], self.rhs_expressions[side] = beta, rhs
            self.beta[side], self.rhs[side] = (
                sp.lambdify((X, Y), beta, "numpy"),
                sp.lambdify((X, Y), rhs, "numpy"),
            )
        if "dirichlet" not in self.types.values():
            raise ValueError("The disk study requires at least one Dirichlet arc")

        self.data.pop("dirichlet", None)
        self.data.update(
            boundary={
                side: {
                    "attribute": i,
                    "type": self.types[side],
                    "data": str(self.rhs_expressions[side]),
                    **(
                        {"beta": str(self.beta_expressions[side])}
                        if self.types[side] == "robin"
                        else {}
                    ),
                }
                for i, side in enumerate(self.sides, 1)
            },
            geometry_order=2,
            solution_order=1,
            manufactured_normal="unit radial normal; coefficient and exact solution evaluated at the discrete arc point",
            solver_boundary_rule="MFEM segment rule of order 15 with curved Jacobian",
            solver_load_rule="MFEM triangle rule of order 15 with curved Jacobian",
            solver_diffusion_rule="MFEM triangle rule of order 15 with curved Jacobian",
            validation_load_rule="12x12 independent Duffy quadrature",
            validation_diffusion_rule="12x12 independent Duffy quadrature",
            validation_domain_rule="12x12 independent Duffy quadrature",
            validation_boundary_rule="12-point Gauss quadrature on quadratic segments",
            true_l2_rule="12x12 independent Duffy quadrature lifted to the exact circle",
        )

    def volume(self, mesh, mapping, edge_nodes, u):
        stiffness = np.zeros((len(mesh.cells), 3, 3))
        load = np.zeros(mesh.cells.shape)
        uh = u[mesh.cells]
        area = lifted_area = squared_error = curved_squared_error = 0.0
        min_a, max_a = math.inf, -math.inf
        points, weights = gauss(12)
        for r, wr in zip(points, weights):
            for s, ws in zip(points, weights):
                bary = np.array(((1 - r) * (1 - s), r, (1 - r) * s))
                point, jac = mapping.sample(bary)
                det, grad = physical_gradients(jac)
                w = wr * ws * (1 - r)
                measure = w * det
                x, y = point.T
                coefficient = evaluate(self.coefficient, x, y)
                min_a, max_a = (
                    min(min_a, float(coefficient.min())),
                    max(max_a, float(coefficient.max())),
                )
                if min_a <= 0:
                    raise ValueError(
                        "Diffusion must be positive at independent volume quadrature points"
                    )
                stiffness += (measure * coefficient)[:, None, None] * np.einsum(
                    "eik,ejk->eij", grad, grad
                )
                load += (measure * evaluate(self.source, x, y))[:, None] * bary
                approximate = np.einsum("ij,j->i", uh, bary)
                area += float(measure.sum())
                curved_squared_error += float(
                    np.sum(measure * (approximate - evaluate(self.exact, x, y)) ** 2)
                )
                lifted, exact_jac = mapping.lift(bary, point, jac, edge_nodes)
                exact_det, _ = physical_gradients(exact_jac)
                lifted_area += w * float(np.sum(exact_det))
                squared_error += w * float(
                    np.sum(
                        exact_det * (approximate - evaluate(self.exact, *lifted.T)) ** 2
                    )
                )
        return (
            stiffness,
            load,
            {
                "true_l2": math.sqrt(squared_error),
                "curved_domain_l2": math.sqrt(curved_squared_error),
                "area": area,
                "lifted_area": lifted_area,
                "exact_area": self.exact_area,
                "coefficient_quadrature_range": [min_a, max_a],
            },
        )

    def boundary_mapping(self, mesh, mapping, edge_nodes):
        return mapping, edge_nodes

    def boundary(self, mesh, mapping, edge_nodes, u):
        load = np.zeros_like(u)
        essential = np.zeros(u.size, dtype=bool)
        fixed = np.zeros_like(u)
        robin_edges, robin_forms = [], []
        arc_loads = {}
        mapping, edge_nodes = self.boundary_mapping(mesh, mapping, edge_nodes)
        curve_tags = mesh.boundary[:, 0]
        dirichlet_error, strong = {}, {}
        points, weights = gauss(12)
        for tag, side in enumerate(self.sides, 1):
            include = mesh.boundary[:, 0] == tag
            edges = mesh.boundary[include, 1:]
            if self.types[side] == "dirichlet":
                dofs = np.unique(edges)
                fixed[dofs] = evaluate(self.rhs[side], *mesh.vertices[dofs].T)
                essential[dofs] = True
                dirichlet_error[side] = float(np.max(abs(u[dofs] - fixed[dofs])))
                continue
            curved = curve_tags == tag
            owner, local = mapping.owner[curved], mapping.local[curved]
            ordered = EDGE_VERTICES[local]
            bary = np.zeros((len(edges), 3))
            indices = np.arange(len(edges))
            edge_load = np.zeros((len(edges), 2))
            edge_form = np.zeros((len(edges), 2, 2))
            squared = 0.0
            for q, weight in zip(points, weights):
                point, normal, speed, _ = mapping.edge_samples(edge_nodes[curved], q)
                x, y = point.T
                edge_shape = np.array((1 - q, q))
                bary[indices, ordered[:, 0]] = 1 - q
                bary[indices, ordered[:, 1]] = q
                mapped, jac = mapping.sample(bary, owner)
                if not np.allclose(mapped, point, rtol=2e-12, atol=2e-12 * self.radius):
                    raise ValueError("Curved trace and volume map are inconsistent")
                _, gradients = physical_gradients(jac)
                gradient = np.einsum("ij,ijk->ik", u[mesh.cells[owner]], gradients)
                diffusion, beta = (
                    evaluate(self.coefficient, x, y),
                    evaluate(self.beta[side], x, y),
                )
                if np.any(diffusion <= 0) or np.any(beta < 0):
                    raise ValueError(
                        f"{side}: require positive diffusion and nonnegative beta"
                    )
                rhs = evaluate(self.rhs[side], x, y)
                trace = np.einsum("ij,j->i", u[edges], edge_shape)
                delta = (
                    diffusion * np.einsum("ij,ij->i", gradient, normal)
                    + beta * trace
                    - rhs
                )
                measure = speed * weight
                squared += float(np.sum(measure * delta**2))
                edge_load += (measure * rhs)[:, None] * edge_shape
                edge_form += (measure * beta)[:, None, None] * np.outer(
                    edge_shape, edge_shape
                )
            strong[side] = math.sqrt(squared)
            arc_load = np.bincount(
                edges.ravel(), weights=edge_load.ravel(), minlength=len(u)
            )
            load += arc_load
            arc_loads[tag] = arc_load
            robin_edges.append(edges)
            robin_forms.append(edge_form)
        return (
            load,
            essential,
            fixed,
            robin_edges,
            robin_forms,
            dirichlet_error,
            strong,
            arc_loads,
        )

    def verify(self, mesh, mids, n, u, spec, *, geometry=None, native_load=None):
        mapping, edge_nodes, geometry = (
            self.geometry(mesh, mids, n) if geometry is None else geometry
        )
        stiffness, load_volume, measures = self.volume(mesh, mapping, edge_nodes, u)
        if not math.isclose(
            measures["lifted_area"], measures["exact_area"], rel_tol=5e-10
        ):
            raise ValueError("Lifted quadrature does not recover the exact disk area")
        (
            boundary,
            essential,
            fixed,
            robin_edges,
            robin_forms,
            dirichlet,
            strong,
            arc_loads,
        ) = self.boundary(mesh, mapping, edge_nodes, u)

        def scatter(values, indices):
            return np.bincount(
                indices.ravel(), weights=values.ravel(), minlength=len(u)
            )

        def action(values):
            result = scatter(
                np.einsum("ijk,ik->ij", stiffness, values[mesh.cells]), mesh.cells
            )
            for edges, forms in zip(robin_edges, robin_forms):
                result += scatter(np.einsum("ijk,ik->ij", forms, values[edges]), edges)
            return result

        load = scatter(load_volume, mesh.cells) + boundary
        residual = action(u) - load
        normalization = float(np.linalg.norm((load - action(fixed))[~essential])) or 1.0
        relative = float(np.linalg.norm(residual[~essential])) / normalization
        weak = {}
        for tag, side in enumerate(self.sides, 1):
            if side in strong:
                ids = np.unique(mesh.boundary[mesh.boundary[:, 0] == tag, 1:])
                weak[side] = (
                    float(np.linalg.norm(residual[ids[~essential[ids]]]))
                    / normalization
                )
        load_evidence = {}
        if native_load is not None:
            native = {int(row[0]): row[1:] for row in np.loadtxt(native_load, ndmin=2)}
            if native.keys() != arc_loads.keys():
                raise ValueError(
                    "Native arc load tags do not match the prescribed natural arcs"
                )
            load_evidence = {
                self.sides[tag - 1]: {
                    "native_integral": float(native[tag].sum()),
                    "reference_integral": float(reference.sum()),
                    "relative_vector_error": float(
                        np.linalg.norm(native[tag] - reference)
                    )
                    / (float(np.linalg.norm(reference)) or 1.0),
                }
                for tag, reference in arc_loads.items()
            }
        return {
            "boundary_load_by_arc": load_evidence,
            "boundary_load_pass": all(
                v["relative_vector_error"] <= 2e-8 for v in load_evidence.values()
            ),
            "geometry": geometry,
            **measures,
            "dirichlet_max_abs_by_arc": dirichlet,
            "natural_strong_l2_by_arc": strong,
            "natural_weak_relative_by_arc": weak,
            "natural_strong_target_met": max(strong.values(), default=0)
            <= spec["target_boundary_l2"],
            "dirichlet_pass": max(dirichlet.values()) <= spec["boundary_abs_tol"],
            "natural_weak_pass": max(weak.values(), default=0)
            <= spec["discrete_residual_rel_tol"],
            "discrete_relative_residual": relative,
            "residual_pass": relative <= spec["discrete_residual_rel_tol"],
        }


def solve_disk(path, binary, mesh_path, n, spec, model, env, fault=None):
    path.mkdir()
    cmd = [binary, mesh_path]
    if fault in (
        "outward_normal",
        "outer_flux_sign",
        "neumann_sign",
        "robin_coefficient",
        "robin_flux_sign",
        "robin_sign",
    ):
        cmd.append(fault)
    wall = execute(cmd, path, path / "run.log", env=env)
    status = json.loads((path / "solver.json").read_text(encoding="utf-8"))
    mesh, mids = read_curved_mesh(path / "used.mesh")
    if not status["converged"] or status["dofs"] != len(mesh.vertices):
        raise ValueError(
            f"{path.name}: expected converged P1 solve on the quadratic geometry"
        )
    field = np.asarray(scalar_p1_values(path / "sol.gf", len(mesh.vertices)))
    record = {
        "n": n,
        **status,
        "solve_wall_s": wall,
        "mesh_sha256": digest(path / "used.mesh"),
        "field_sha256": digest(path / "sol.gf"),
    }
    try:
        geometry = (
            model.geometry(mesh, mids, n, fault=fault)
            if fault in ("wrong_area", "inward_normal_reversed")
            else model.geometry(mesh, mids, n)
        )
    except ValueError as exc:
        record.update(geometry_issue=str(exc), rejected_by=["geometry"])
    else:
        record.update(
            model.verify(
                mesh,
                mids,
                n,
                field,
                spec,
                geometry=geometry,
                native_load=path / "native_boundary_load.dat"
                if getattr(model, "trace_load", False)
                else None,
            )
        )
        record["rejected_by"] = [
            check
            for check in ("dirichlet", "natural_weak", "residual", "boundary_load")
            if not record[check + "_pass"]
        ]
    write_json(path / "verdict.json", record)
    return record


def run_disk(
    args,
    out,
    build_root,
    spec,
    *,
    model_class=DiskData,
    extra_files=(),
    controls=None,
    title="Disk",
    invalid_status="invalid_disk_spec",
):
    out.mkdir()
    replay = out / "replay"
    replay.mkdir()
    for name in (
        "select_mesh.py",
        "disk_study.py",
        "disk_mesh.py",
        "l_mesh.py",
        "boundary_study.py",
        "manufactured.py",
        "run.py",
        "CMakeLists.txt",
        "boundary_solver.cpp.in",
        *extra_files,
    ):
        shutil.copyfile(ROOT / name, replay / name)
    shutil.copyfile(args.problem, out / "problem.md")
    try:
        model = model_class(spec)
        mesh, mids = model.mesh(model.levels[0])
        model.verify(mesh, mids, model.levels[0], np.zeros(len(mesh.vertices)), spec)
    except (ValueError, NotImplementedError) as exc:
        write_json(out / "spec.json", spec)
        write_json(
            out / "results.json",
            {"status": invalid_status, "selected": None, "reason": str(exc)},
        )
        hash_archive(out)
        print(exc, flush=True)
        return None
    write_json(out / "spec.json", {**spec, "derived_data": model.data})
    programs, mfem_dir, env, versions = toolchain(args.msys2_root)
    versions["expression_dependencies"] = {"sympy": version("sympy")}
    write_json(out / "toolchain.json", versions)
    source = render_candidate(
        (replay / "boundary_solver.cpp.in").read_text(encoding="utf-8-sig"),
        model,
        sides=model.sides,
        cell_geometry="TRIANGLE",
    )
    (out / "candidate.cpp").write_text(source, encoding="utf-8")
    binary = (
        build(
            out,
            build_root,
            programs,
            mfem_dir,
            env,
            "solver",
            ["-DBOUNDARY_STUDY=ON", f"-DSOURCE_DIR={out.as_posix()}"],
        )
        / "candidate.exe"
    )
    levels, estimates = [], []
    previous = None
    for n in model.levels:
        mesh_path = out / f"mesh-{n}.mesh"
        write_curved_mesh(mesh_path, *model.mesh(n))
        path = out / f"grid-{n}"
        row = solve_disk(path, binary, mesh_path, n, spec, model, env)
        if row["rejected_by"]:
            raise ValueError(
                f"{n}: disk solve rejected: {row['rejected_by']}, {row.get('geometry_issue', '')}"
            )
        error = row["true_l2"]
        order = math.log2(previous / error) if previous and error else None
        estimate = {
            "n": n,
            "dofs": row["dofs"],
            "true_l2": error,
            "observed_order": order,
            "meets_target": error <= spec["target_l2"]
            and row["natural_strong_target_met"],
        }
        nesting = getattr(model, "check_nested", None)
        if nesting is not None and levels:
            row["verified_coarse_edges"] = nesting(out, n)
        estimates.append(estimate)
        row.update(estimate)
        levels.append(row)
        write_json(path / "verdict.json", row)
        previous = error
        print(
            f"{n}: {title} L2 {error:.8g}; order {order}; residual {row['discrete_relative_residual']:.3g}; boundary {row['natural_strong_l2_by_arc']}",
            flush=True,
        )

    negative = {}
    if args.geometry_controls:
        for fault, expected in controls or (
            ("wrong_radius", "geometry"),
            ("outward_normal", "natural_weak"),
            ("wrong_arc_tag", "geometry"),
        ):
            n = 16
            mesh_path = out / f"wrong-{fault}.mesh"
            write_curved_mesh(mesh_path, *model.mesh(n, fault))
            row = solve_disk(
                out / f"wrong-{fault}", binary, mesh_path, n, spec, model, env, fault
            )
            if expected not in row["rejected_by"]:
                raise ValueError(f"Failed to reject disk fault: {fault}")
            negative[fault] = row
    selected = next((row for row in estimates if row["meets_target"]), None)
    write_json(
        out / "results.json",
        {
            "status": "selected"
            if selected
            else "target_unresolved_within_grid_budget",
            "target_l2": spec["target_l2"],
            "target_boundary_l2": spec["target_boundary_l2"],
            "error_measure": "true_l2",
            "selected": selected,
            "levels": levels,
            "estimates": estimates,
            "negative_controls": negative,
        },
    )
    lines = [
        f"# {title} Poisson study",
        "",
        "| Level | P1 DOFs | True L2 error | Observed order | Max radial defect | Max flux-law L2 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in levels:
        order = "—" if row["observed_order"] is None else f"{row['observed_order']:.4f}"
        flux = max(row["natural_strong_l2_by_arc"].values(), default=0)
        lines.append(
            f"| {row['n']} | {row['dofs']} | {row['true_l2']:.8g} | {order} | {row['geometry']['max_radial_defect']:.8g} | {flux:.8g} |"
        )
    lines.extend(
        [
            "",
            f"Selected level: {selected['n'] if selected else 'unresolved'}.",
            "",
            f"Rejected faults: {', '.join(negative) or 'none requested'}.",
        ]
    )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    hash_archive(out)
    return selected
