"""A triangular disk mesh with quadratic MFEM geometry and exact-circle integration."""

from dataclasses import dataclass
import math

import numpy as np

from l_mesh import TriangleMesh, cross
from manufactured import gauss


ARCS = ("northeast", "northwest", "southwest", "southeast")
EDGE_VERTICES = np.array(((0, 1), (1, 2), (2, 0)))
REFERENCE_GRAD = np.array(((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0)))


def disk_domain(geometry):
    if set(geometry) != {"type", "center", "radius"}:
        raise ValueError("Disk geometry requires center and radius")
    center, radius = geometry["center"], geometry["radius"]
    if (
        not isinstance(center, list)
        or len(center) != 2
        or not all(
            type(value) in (int, float) and math.isfinite(value)
            for value in [*center, radius]
        )
        or radius <= 0
    ):
        raise ValueError("Disk center must be finite and radius finite and positive")
    x, y = center
    return [x - radius, x + radius, y - radius, y + radius]


def sector_mesh(center, radius, n, fault=None):
    """Split eight sectors into similar reference triangles, mapped in polar coordinates."""
    m = n // 4
    vertices = [tuple(center)]
    indices, cells, boundary = {}, [], []
    used_radius = 1.05 * radius if fault == "wrong_radius" else radius

    def vertex(sector, i, j):
        level = i + j
        if level == 0:
            return 0
        key = ((sector + 1) % 8, level, 0) if i == 0 else (sector, i, j)
        if key not in indices:
            angle = (sector + j / level) * math.pi / 4
            distance = used_radius * level / m
            indices[key] = len(vertices)
            vertices.append(
                (
                    center[0] + distance * math.cos(angle),
                    center[1] + distance * math.sin(angle),
                )
            )
        return indices[key]

    for sector in range(8):
        for i in range(m):
            for j in range(m - i):
                a, b, c = (
                    vertex(sector, i, j),
                    vertex(sector, i + 1, j),
                    vertex(sector, i, j + 1),
                )
                cells.append((a, b, c))
                if i + j < m - 1:
                    cells.append((b, vertex(sector, i + 1, j + 1), c))
        tag = sector // 2 + 1
        if fault == "wrong_arc_tag" and tag in (2, 3):
            tag = 5 - tag
        for j in range(m):
            boundary.append(
                (tag, vertex(sector, m - j, j), vertex(sector, m - j - 1, j + 1))
            )
    mesh = TriangleMesh(np.asarray(vertices), np.asarray(cells), np.asarray(boundary))
    edge_index, _ = index_edges(mesh.cells)
    boundary_keys = {tuple(sorted((a, b))) for _, a, b in mesh.boundary}
    mids = np.empty((len(edge_index), 2))
    for (a, b), index in edge_index.items():
        midpoint = (mesh.vertices[a] + mesh.vertices[b]) * 0.5
        if (a, b) in boundary_keys:
            vector = midpoint - center
            midpoint = center + used_radius * vector / np.linalg.norm(vector)
        mids[index] = midpoint
    return mesh, mids


def index_edges(cells):
    """MFEM H1 triangle edge DOFs follow first occurrence of the undirected edges."""
    unique = {}
    local_ids = np.empty(cells.shape, dtype=int)
    for i, cell in enumerate(cells):
        for j, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
            key = tuple(sorted((int(cell[a]), int(cell[b]))))
            local_ids[i, j] = unique.setdefault(key, len(unique))
    return unique, local_ids


def write_curved_mesh(path, mesh, mids):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"MFEM mesh v1.0\n\ndimension\n2\n\nelements\n{len(mesh.cells)}\n")
        for a, b, c in mesh.cells:
            stream.write(f"1 2 {a} {b} {c}\n")
        stream.write(f"\nboundary\n{len(mesh.boundary)}\n")
        for tag, a, b in mesh.boundary:
            stream.write(f"{tag} 1 {a} {b}\n")
        stream.write(f"\nvertices\n{len(mesh.vertices)}\nnodes\nFiniteElementSpace\n")
        stream.write("FiniteElementCollection: H1_2D_P2\nVDim: 2\nOrdering: 1\n\n")
        for x, y in np.vstack((mesh.vertices, mids)):
            stream.write(f"{x:.17g} {y:.17g}\n")


def read_curved_mesh(path):
    lines = [
        line.partition("#")[0].strip()
        for line in path.read_text(encoding="ascii").splitlines()
    ]
    lines = [line for line in lines if line]

    def section(name):
        start = lines.index(name) + 1
        count = int(lines[start])
        return np.array(
            [row.split() for row in lines[start + 1 : start + 1 + count]], dtype=int
        )

    cells, boundary = section("elements"), section("boundary")
    start = lines.index("vertices")
    nv = int(lines[start + 1])
    header = [
        "nodes",
        "FiniteElementSpace",
        "FiniteElementCollection: H1_2D_P2",
        "VDim: 2",
        "Ordering: 1",
    ]
    if (
        lines[start + 2 : start + 7] != header
        or lines[lines.index("dimension") + 1] != "2"
    ):
        raise ValueError("Expected MFEM's two-dimensional quadratic geometry nodes")
    nodes = np.array([row.split() for row in lines[start + 7 :]], dtype=float)
    if (
        nodes.ndim != 2
        or nodes.shape[1] != 2
        or not np.isfinite(nodes).all()
        or cells.shape[1] != 5
        or boundary.shape[1] != 4
        or not np.all(cells[:, :2] == (1, 2))
        or not np.all(boundary[:, 1] == 1)
    ):
        raise ValueError(
            "Expected finite quadratic triangle coordinates and segment boundaries"
        )
    cells, boundary = cells[:, 2:], boundary[:, [0, 2, 3]]
    if (
        np.any(cells < 0)
        or np.any(cells >= nv)
        or np.any(boundary[:, 1:] < 0)
        or np.any(boundary[:, 1:] >= nv)
    ):
        raise ValueError("Mesh references missing vertices")
    return TriangleMesh(nodes[:nv], cells, boundary), nodes[nv:]


@dataclass
class CurveMap:
    nodes: np.ndarray
    delta: np.ndarray
    owner: np.ndarray
    local: np.ndarray
    center: np.ndarray
    radius: float

    def sample(self, bary, element_ids=None):
        """Return physical points and Jacobians for the archived quadratic geometry."""
        # A single barycentric point is broadcast across the mesh; a boundary
        # query passes one row per owner and uses the same reference derivatives.
        a, b = EDGE_VERTICES.T
        values = 4 * bary[..., a] * bary[..., b]
        derivatives = 4 * (
            bary[..., a, None] * REFERENCE_GRAD[b]
            + bary[..., b, None] * REFERENCE_GRAD[a]
        )
        nodes, delta = (
            (self.nodes, self.delta)
            if element_ids is None
            else (self.nodes[element_ids], self.delta[element_ids])
        )
        physical = np.einsum("...j,...jk->...k", bary, nodes) + np.einsum(
            "...j,...jk->...k", values, delta
        )
        jac = np.einsum("...ji,jk->...ik", nodes, REFERENCE_GRAD) + np.einsum(
            "...ji,...jk->...ik", delta, derivatives
        )
        return physical, jac

    def edge_samples(self, nodes, q):
        """Sample points, unit outward normals and arc speed on oriented boundary edges."""
        start, mid, end = nodes.transpose(1, 0, 2)
        point = (
            (1 - q) * start + q * end + 4 * q * (1 - q) * (mid - (start + end) * 0.5)
        )
        tangent = end - start + 4 * (1 - 2 * q) * (mid - (start + end) * 0.5)
        speed = np.linalg.norm(tangent, axis=1)
        normal = np.stack((tangent[:, 1], -tangent[:, 0]), axis=1) / speed[:, None]
        return point, normal, speed, tangent

    def lift(self, bary, points, jac, edge_nodes):
        """Lift boundary triangles to the exact circle, fixing the other edges."""
        a, b = EDGE_VERTICES[self.local].T
        t = bary[a] + bary[b]
        s = bary[b] / t
        start, mid, end = edge_nodes.transpose(1, 0, 2)
        bend = mid - (start + end) * 0.5
        curve = (
            (1 - s[:, None]) * start
            + s[:, None] * end
            + (4 * s * (1 - s))[:, None] * bend
        )
        tangent = end - start + (4 * (1 - 2 * s))[:, None] * bend
        radial = curve - self.center
        length = np.linalg.norm(radial, axis=1)
        unit = radial / length[:, None]
        delta = (self.radius - length)[:, None] * unit
        derivative = (self.radius / length - 1)[:, None] * tangent - (
            self.radius / length * np.einsum("ij,ij->i", unit, tangent)
        )[:, None] * unit
        dt = REFERENCE_GRAD[a] + REFERENCE_GRAD[b]
        points[self.owner] += t[:, None] ** 2 * delta
        jac[self.owner] += (
            2 * t[:, None, None] * delta[:, :, None] * dt[:, None, :]
            + derivative[:, :, None]
            * (t[:, None] * REFERENCE_GRAD[b] - bary[b, None] * dt)[:, None, :]
        )
        return points, jac


def check_disk(mesh, mids, center, radius, n):
    """Check topology and curved nodes against the frozen geometry and arc partition."""
    scale = 5e-11 * radius + 8 * max(math.ulp(float(x)) for x in center)
    m = n // 4
    if len(mesh.cells) != 8 * m * m or len(mesh.boundary) != 8 * m:
        raise ValueError("Unexpected triangle or circle-arc count")
    edge_index, edge_ids = index_edges(mesh.cells)
    if (
        mids.shape != (len(edge_index), 2)
        or len(mesh.vertices) - len(edge_index) + len(mesh.cells) != 1
    ):
        raise ValueError(
            "Inconsistent quadratic edge nodes or disk Euler characteristic"
        )
    triangles = mesh.vertices[mesh.cells]
    if np.any(
        cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]) <= 0
    ):
        raise ValueError("Degenerate or inverted triangle")
    counts = np.bincount(edge_ids.ravel(), minlength=len(mids))
    endpoints = mesh.boundary[:, 1:]
    boundary_ids = np.array(
        [edge_index.get(tuple(sorted(pair)), -1) for pair in endpoints]
    )
    if (
        np.any(boundary_ids < 0)
        or np.any(counts > 2)
        or len(set(boundary_ids)) != len(boundary_ids)
        or set(boundary_ids) != set(np.flatnonzero(counts == 1))
    ):
        raise ValueError("Circle segments do not match single-owner triangle edges")
    lookup = {
        edge: slot for slot, edge in enumerate(edge_ids.ravel()) if counts[edge] == 1
    }
    owners, local = divmod(np.array([lookup[edge] for edge in boundary_ids]), 3)
    if len(set(owners)) != len(owners) or not np.array_equal(
        mesh.cells[owners[:, None], EDGE_VERTICES[local]], endpoints
    ):
        raise ValueError(
            "Expected one positively oriented curved edge per boundary triangle"
        )

    radius_at_nodes = np.linalg.norm(
        np.vstack((mesh.vertices[endpoints[:, 0]], mids[boundary_ids])) - center, axis=1
    )
    if np.max(abs(radius_at_nodes - radius)) > scale:
        raise ValueError(
            "Curved boundary control points do not match the requested radius"
        )
    edge_points = np.stack(
        (
            mesh.vertices[endpoints[:, 0]],
            mids[boundary_ids],
            mesh.vertices[endpoints[:, 1]],
        ),
        axis=1,
    )
    radial = edge_points - center
    edge_angles = np.mod(np.arctan2(radial[:, :, 1], radial[:, :, 0]), 2 * np.pi)
    half_step = np.pi / (8 * m)
    if not np.allclose(
        np.mod(np.diff(edge_angles, axis=1), 2 * np.pi),
        half_step,
        atol=scale / radius,
        rtol=0,
    ):
        raise ValueError("Arc endpoints and quadratic midpoints are out of order")
    angles = edge_angles[:, 1]
    tags = mesh.boundary[:, 0]
    if not np.array_equal(tags, (angles / (np.pi / 2)).astype(int) + 1):
        raise ValueError("Curved arc attribute is assigned to the wrong quadrant")
    expected_angles = (np.arange(8 * m) + 0.5) * (np.pi / 4 / m)
    if not np.allclose(np.sort(angles), expected_angles, rtol=0, atol=scale / radius):
        raise ValueError(
            "Circle-arc spacing or coverage differs from the requested refinement"
        )
    if np.any(np.linalg.norm(mesh.vertices - center, axis=1) > radius + scale):
        raise ValueError("Interior vertex lies outside the requested disk")
    if not np.allclose(
        mesh.vertices.min(axis=0), center - radius, rtol=0, atol=scale
    ) or not np.allclose(
        mesh.vertices.max(axis=0), center + radius, rtol=0, atol=scale
    ):
        raise ValueError("Disk bounding box does not match its center and radius")

    delta = mids[edge_ids] - triangles[:, EDGE_VERTICES].mean(axis=2)
    mapping = CurveMap(triangles, delta, owners, local, center, radius)
    max_radius_error, min_normal_dot = 0.0, 1.0
    length = 0.0
    angles_points, weights = gauss(12)
    for q, weight in zip(angles_points, weights):
        p, normal, speed, _ = mapping.edge_samples(edge_points, q)
        distance = np.linalg.norm(p - center, axis=1)
        max_radius_error = max(max_radius_error, float(np.max(abs(distance - radius))))
        min_normal_dot = min(
            min_normal_dot,
            float(
                np.min(np.einsum("ij,ij->i", normal, (p - center) / distance[:, None]))
            ),
        )
        length += weight * float(np.sum(speed))
    if min_normal_dot < 0.99:
        raise ValueError("Boundary tangents do not give outward normals")
    if max_radius_error > 0.02 * radius * (np.pi / 4 / m) ** 4:
        raise ValueError("Quadratic arc deviates from its expected circle accuracy")
    return (
        mapping,
        edge_points,
        {
            "max_radial_defect": max_radius_error,
            "min_outward_radial_dot": min_normal_dot,
            "arc_length": length,
            "exact_circumference": 2 * math.pi * radius,
            "triangles": len(mesh.cells),
            "boundary_segments": len(mesh.boundary),
        },
    )
