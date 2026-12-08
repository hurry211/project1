"""First perforated-rectangle qualification: Dirichlet data on both components."""

import math

import numpy as np
import sympy as sp

from disk_mesh import CurveMap, EDGE_VERTICES, index_edges, read_curved_mesh
from boundary_study import boundary_expression
from disk_study import DiskData, run_disk
from l_mesh import TriangleMesh, cross
from manufactured import DiffusionData, X, Y, expression, gauss


class HoleData(DiskData):
    hole_types = ("dirichlet", "neumann", "robin")

    @staticmethod
    def curve_mask(mesh):
        return mesh.boundary[:, 0] <= 4

    levels = (16, 32, 64, 128, 256)
    sides = (
        "hole_right",
        "hole_top",
        "hole_left",
        "hole_bottom",
        "outer_right",
        "outer_top",
        "outer_left",
        "outer_bottom",
    )

    def __init__(self, spec):
        DiffusionData.__init__(self, spec)
        geometry = spec["geometry"]
        if set(geometry) != {"type", "center", "radius"}:
            raise ValueError("Specify hole center and radius")
        center, radius = geometry["center"], geometry["radius"]
        if (
            not isinstance(center, list)
            or len(center) != 2
            or not all(
                type(v) in (int, float) and math.isfinite(v) for v in [*center, radius]
            )
            or radius <= 0
        ):
            raise ValueError("Invalid circular hole")
        self.center, self.radius = np.asarray(center), radius
        x0, x1, y0, y1 = self.domain
        if (
            min(center[0] - x0, x1 - center[0], center[1] - y0, y1 - center[1])
            <= radius
        ):
            raise ValueError("The circular hole must lie strictly inside the rectangle")
        self.corners = np.array(((x1, y0), (x1, y1), (x0, y1), (x0, y0)))
        edges = spec["boundary"]
        if not isinstance(edges, dict) or set(edges) != set(self.sides):
            raise ValueError("Specify the four hole arcs and four outer sides")
        x, y = X - expression(center[0]), Y - expression(center[1])
        exact = self.exact_expression
        flux = (
            -self.coefficient_expression
            * (x * sp.diff(exact, X) + y * sp.diff(exact, Y))
            / sp.sqrt(x * x + y * y)
        )
        self.types, self.beta_expressions, self.rhs_expressions = {}, {}, {}
        self.rhs, self.beta = {}, {}
        self.flux_expressions = dict.fromkeys(self.sides[:4], flux)
        for side, derivative in zip(
            self.sides[4:],
            (
                sp.diff(exact, X),
                sp.diff(exact, Y),
                -sp.diff(exact, X),
                -sp.diff(exact, Y),
            ),
        ):
            self.flux_expressions[side] = self.coefficient_expression * derivative
        for side in self.sides:
            edge = edges[side]
            allowed = self.hole_types
            if not isinstance(edge, dict) or edge.get("type") not in allowed:
                raise ValueError(f"{side}: expected one of {allowed}")
            kind = edge["type"]
            if set(edge) != ({"type", "beta"} if kind == "robin" else {"type"}):
                raise ValueError(f"{side}: unexpected boundary data")
            beta = (
                boundary_expression(edge["beta"], side)
                if kind == "robin"
                else sp.S.Zero
            )
            rhs = (
                exact
                if kind == "dirichlet"
                else self.flux_expressions[side] + beta * exact
            )
            (
                self.types[side],
                self.beta_expressions[side],
                self.rhs_expressions[side],
            ) = kind, beta, rhs
            self.rhs[side] = sp.lambdify((X, Y), rhs, "numpy")
            self.beta[side] = sp.lambdify((X, Y), beta, "numpy")
        if "dirichlet" not in self.types.values():
            raise ValueError(
                "At least one Dirichlet side or arc is required for this study"
            )
        self.trace_load = any(kind != "dirichlet" for kind in self.types.values())
        self.data = {
            "source": self.data["source"],
            "geometry_order": 2,
            "solution_order": 1,
            "boundaries": {
                s: {
                    "tag": i,
                    "type": self.types[s],
                    "data": str(self.rhs_expressions[s]),
                    "beta": str(self.beta_expressions[s]),
                }
                for i, s in enumerate(self.sides, 1)
            },
            "error_domain": "Exact rectangle minus exact circular hole",
        }

    @property
    def exact_area(self):
        x0, x1, y0, y1 = self.domain
        return (x1 - x0) * (y1 - y0) - math.pi * self.radius**2

    def mesh(self, n, fault=None):
        if fault == "wrong_level":
            n //= 2
        m, t = n // 4, np.arange(n // 4)[:, None] / (n // 4)
        outer = np.concatenate(
            [
                (1 - t) * a + t * b
                for a, b in zip(self.corners, np.roll(self.corners, -1, axis=0))
            ]
        )
        center = self.center + ([0.04, 0] if fault == "shifted_center" else [0, 0])
        radius = self.radius * (1.08 if fault == "wrong_radius" else 1)
        rays = outer - center
        inner = center + radius * rays / np.linalg.norm(rays, axis=1)[:, None]
        vertices = np.vstack(
            [(1 - j / m) * inner + (j / m) * outer for j in range(m + 1)]
        )
        cells, boundary = [], []
        for i in range(n):
            k = (i + 1) % n
            for j in range(m):
                a, b, c, d = j * n + i, (j + 1) * n + i, (j + 1) * n + k, j * n + k
                cells.extend(((a, b, c), (a, c, d)))
            itag, otag = i // m + 1, i // m + 5
            if fault == "swapped_components":
                itag, otag = otag, itag
            if fault == "wrong_angle":
                itag = (itag % 4) + 1
            boundary.append((otag, m * n + i, m * n + k))
            if fault != "missing_hole":
                boundary.append((itag, k, i))
        if fault == "missing_hole":
            center_id = len(vertices)
            vertices = np.vstack((vertices, center))
            cells.extend((center_id, i, (i + 1) % n) for i in range(n))
        if fault == "missing_segment":
            del boundary[1]
        if fault == "duplicate_segment":
            boundary.append(boundary[1])
        if fault == "component_label_confusion":
            outer_tag, a, b = boundary[0]
            inner_tag, c, d = boundary[1]
            boundary[:2] = [(inner_tag, a, b), (outer_tag, c, d)]
        mesh = TriangleMesh(vertices, np.asarray(cells), np.asarray(boundary))
        edges, _ = index_edges(mesh.cells)
        mids = np.array([(vertices[a] + vertices[b]) * 0.5 for a, b in edges])
        if fault != "missing_hole":
            for i in range(n):
                midpoint = edges[tuple(sorted((i, (i + 1) % n)))]
                radial = mids[midpoint] - center
                mids[midpoint] = center + radius * radial / np.linalg.norm(radial)
        return mesh, mids

    def geometry(self, mesh, mids, n, *, fault=None):
        m = n // 4
        _, ids = index_edges(mesh.cells)
        tags = mesh.boundary[:, 0]
        if len(mesh.vertices) - len(mids) + len(mesh.cells) != 0:
            raise ValueError("Mesh does not have the Euler characteristic of one hole")
        if len(tags) != 2 * n or len(mesh.cells) != 2 * n * m:
            raise ValueError("Incorrect refinement level or boundary segment count")
        counts = np.bincount(ids.ravel(), minlength=len(mids))
        edges, _ = index_edges(mesh.cells)
        bid = np.array([edges[tuple(sorted(pair))] for pair in mesh.boundary[:, 1:]])
        if set(bid) != set(np.flatnonzero(counts == 1)) or np.any(counts > 2):
            raise ValueError("Invalid boundary incidence")
        first = {e: i for i, e in enumerate(ids.ravel()) if counts[e] == 1}
        owners, local = divmod(np.array([first[e] for e in bid]), 3)
        ends = mesh.cells[owners[:, None], EDGE_VERTICES[local]]
        if not np.array_equal(ends, mesh.boundary[:, 1:]):
            raise ValueError("Boundary orientation disagrees with element orientation")
        v = mesh.vertices
        cycles = dict(ends)
        if len(cycles) != 2 * n or set(cycles) != set(ends[:, 1]):
            raise ValueError("Boundary incidence does not form closed loops")
        pending, components = set(cycles), []
        while pending:
            start = i = min(pending)
            loop = []
            while i in pending:
                pending.remove(i)
                loop.append(i)
                i = cycles[i]
            if i != start:
                raise ValueError("Boundary loop fails to close")
            components.append(loop)
        if sorted(map(len, components)) != [n, n]:
            raise ValueError("Expected exactly two boundary components")
        curve = np.stack((v[ends[:, 0]], mids[bid], v[ends[:, 1]]), axis=1)
        inner = tags <= 4
        normal_outer = np.array(((1, 0), (0, 1), (-1, 0), (0, -1)))
        x0, x1, y0, y1 = self.domain
        if not np.allclose(
            v.min(axis=0), (x0, y0), atol=1e-11, rtol=0
        ) or not np.allclose(v.max(axis=0), (x1, y1), atol=1e-11, rtol=0):
            raise ValueError("Wrong outer rectangle bounds")
        if (
            inner.sum() != n
            or np.max(
                abs(np.linalg.norm(curve[inner] - self.center, axis=2) - self.radius)
            )
            > 1e-10 * self.radius
        ):
            raise ValueError("Incorrect hole center, radius or inner component labels")
        ray = curve[inner, 1] - self.center
        corner_rays = self.corners - self.center
        idx = tags[inner] - 1
        if np.any(cross(corner_rays[idx], ray) < 0) or np.any(
            cross(ray, corner_rays[(idx + 1) % 4]) < 0
        ):
            raise ValueError("Hole angle partition is labelled incorrectly")
        for tag, axis, coordinate in ((5, 0, x1), (6, 1, y1), (7, 0, x0), (8, 1, y0)):
            if np.sum(tags == tag) != m or not np.allclose(
                curve[tags == tag, :, axis], coordinate, atol=1e-11, rtol=0
            ):
                raise ValueError("Outer boundary attributes do not match the rectangle")
        vertex_sets = {tag: set(ends[tags == tag].ravel()) for tag in range(1, 9)}
        junctions = {"hole": [], "outer": []}
        for component, start in (("hole", 1), ("outer", 5)):
            for i in range(4):
                tag, following = start + i, start + (i + 1) % 4
                common = vertex_sets[tag] & vertex_sets[following]
                if len(common) != 1 or np.sum(tags == tag) != m:
                    raise ValueError(
                        f"{component} partition has a missing or overlapping section"
                    )
                actual = v[next(iter(common))]
                expected = self.corners[(i + 1) % 4]
                if component == "hole":
                    ray = expected - self.center
                    expected = self.center + self.radius * ray / np.linalg.norm(ray)
                if not np.allclose(actual, expected, atol=1e-11, rtol=0):
                    raise ValueError(
                        f"{component} partition junction does not match the requested corner ray"
                    )
                junctions[component].append(
                    {"tags": [tag, following], "point": actual.tolist()}
                )
        tri = v[mesh.cells]
        delta = mids[ids] - tri[:, EDGE_VERTICES].mean(axis=2)
        mapping = CurveMap(
            tri, delta, owners[inner], local[inner], self.center, self.radius
        )
        length, flux_area, min_dot, defect = 0.0, 0.0, 1.0, 0.0
        for q, w in zip(*gauss(12)):
            p, normal, speed, tangent = mapping.edge_samples(curve, q)
            if fault == "inward_normal_reversed":
                normal[inner] *= -1
            radial = p[inner] - self.center
            distance = np.linalg.norm(radial, axis=1)
            min_dot = min(
                min_dot,
                float(np.min(-np.sum(radial * normal[inner], axis=1) / distance)),
            )
            if not np.allclose(
                normal[~inner], normal_outer[tags[~inner] - 5], atol=1e-11, rtol=0
            ):
                raise ValueError("Outer boundary normal is incorrect")
            defect = max(defect, float(np.max(abs(distance - self.radius))))
            length += w * float(speed.sum())
            flux_area += 0.5 * w * float(np.sum(cross(p, tangent)))
        if min_dot < 0.99:
            raise ValueError("Hole normals must point into the hole")
        perimeter = 2 * (x1 - x0 + y1 - y0) + 2 * math.pi * self.radius
        if fault == "wrong_area":
            flux_area = (x1 - x0) * (y1 - y0)
        if abs(length - perimeter) > 2e-3 or abs(flux_area - self.exact_area) > 2e-3:
            raise ValueError(
                "Curved perimeter or signed boundary area does not match perforated geometry"
            )
        return (
            mapping,
            curve[inner],
            {
                "boundary_components": 2,
                "partition_junctions": junctions,
                "outer_width": x1 - x0,
                "outer_height": y1 - y0,
                "hole_center": self.center.tolist(),
                "hole_radius": self.radius,
                "minimum_inward_radial_dot": min_dot,
                "max_radial_defect": defect,
                "boundary_length": length,
                "exact_boundary_length": perimeter,
                "signed_boundary_area": flux_area,
                "exact_area": self.exact_area,
            },
        )

    def boundary_mapping(self, mesh, mapping, edge_nodes):
        edge_index, ids = index_edges(mesh.cells)
        boundary_ids = [
            edge_index[tuple(sorted(pair))] for pair in mesh.boundary[:, 1:]
        ]
        slots = {edge: i for i, edge in enumerate(ids.ravel())}
        owners, local = divmod(np.array([slots[edge] for edge in boundary_ids]), 3)
        a, b = mesh.vertices[mesh.boundary[:, 1:]].transpose(1, 0, 2)
        points = np.stack((a, (a + b) * 0.5 + mapping.delta[owners, local], b), axis=1)
        return CurveMap(
            mapping.nodes, mapping.delta, owners, local, self.center, self.radius
        ), points

    def verify(self, mesh, mids, n, u, spec, **kwargs):
        result = super().verify(mesh, mids, n, u, spec, **kwargs)
        groups = {}
        for component, sides in (("hole", self.sides[:4]), ("outer", self.sides[4:])):
            groups[component] = {
                "dirichlet_max_abs": {
                    s: v
                    for s, v in result["dirichlet_max_abs_by_arc"].items()
                    if s in sides
                },
                "neumann_l2": {
                    s: v
                    for s, v in result["natural_strong_l2_by_arc"].items()
                    if s in sides and self.types[s] == "neumann"
                },
                "robin_l2": {
                    s: v
                    for s, v in result["natural_strong_l2_by_arc"].items()
                    if s in sides and self.types[s] == "robin"
                },
                "native_boundary_load": {
                    s: v
                    for s, v in result["boundary_load_by_arc"].items()
                    if s in sides
                },
            }
        result["boundary_components"] = groups
        return result

    def check_nested(self, out, n):
        coarse, _ = read_curved_mesh(out / f"grid-{n // 2}" / "used.mesh")
        fine, _ = read_curved_mesh(out / f"grid-{n}" / "used.mesh")
        nc = n // 2
        ids = np.arange(len(coarse.vertices))
        shared = 2 * (ids // nc) * n + 2 * (ids % nc)
        if not np.allclose(coarse.vertices, fine.vertices[shared], atol=1e-12, rtol=0):
            raise ValueError("Coarse ring vertices are missing on the fine grid")
        edge, _ = index_edges(fine.cells)
        coarse_edges, _ = index_edges(coarse.cells)
        for a, b in coarse_edges:
            ja, ia = divmod(a, nc)
            jb, ib = divmod(b, nc)
            ib = ib + nc if ib - ia < -1 else ib - nc if ib - ia > 1 else ib
            mid = (ja + jb) * n + (ia + ib) % n
            if (
                tuple(sorted((shared[a], mid))) not in edge
                or tuple(sorted((mid, shared[b]))) not in edge
            ):
                raise ValueError(
                    "Coarse logical edges do not split into two fine edges"
                )
        if len(fine.cells) != 4 * len(coarse.cells):
            raise ValueError("Incorrect uniform refinement ratio")
        return len(coarse_edges)


def run_hole(args, out, build_root, spec):
    controls = tuple(
        (f, "geometry")
        for f in (
            "missing_hole",
            "wrong_radius",
            "shifted_center",
            "swapped_components",
            "wrong_angle",
            "wrong_level",
            "wrong_area",
            "inward_normal_reversed",
        )
    )
    kinds = (
        {
            edge.get("type")
            for edge in spec["boundary"].values()
            if isinstance(edge, dict)
        }
        if isinstance(spec["boundary"], dict)
        else set()
    )
    if "neumann" in kinds:
        controls = (
            ("outward_normal", "boundary_load"),
            ("neumann_sign", "boundary_load"),
            ("swapped_components", "geometry"),
        )
    if "robin" in kinds:
        controls = (
            ("robin_coefficient", "natural_weak"),
            ("robin_flux_sign", "boundary_load"),
            ("robin_sign", "natural_weak"),
            ("wrong_angle", "geometry"),
        )
    edges = spec["boundary"]
    if isinstance(edges, dict) and any(
        isinstance(edges.get(s), dict) and edges[s].get("type") != "dirichlet"
        for s in HoleData.sides[4:]
    ):
        controls = (
            ("swapped_components", "geometry"),
            ("wrong_angle", "geometry"),
            ("outward_normal", "boundary_load"),
            ("robin_coefficient", "natural_weak"),
            ("outer_flux_sign", "boundary_load"),
            ("missing_segment", "geometry"),
            ("duplicate_segment", "geometry"),
            ("component_label_confusion", "geometry"),
        )
    return run_disk(
        args,
        out,
        build_root,
        spec,
        model_class=HoleData,
        extra_files=("hole_study.py",),
        controls=controls,
        title="Perforated rectangle",
        invalid_status="invalid_hole_spec",
    )
