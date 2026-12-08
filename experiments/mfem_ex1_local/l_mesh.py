"""Construct and independently validate the linear triangular L mesh family."""
from dataclasses import dataclass

import numpy as np

SIDES = ("bottom", "right_lower", "notch_horizontal", "notch_vertical", "top_left", "left")
NORMALS = ((0, -1), (1, 0), (0, 1), (1, 0), (0, 1), (-1, 0))


@dataclass
class TriangleMesh:
    vertices: np.ndarray
    cells: np.ndarray
    boundary: np.ndarray


@dataclass
class CheckedGeometry:
    boundary_owner: np.ndarray
    outward_normals: np.ndarray
    evidence: dict


def generate_l(domain, n, fault=None):
    xmin, xmax, ymin, ymax = domain
    nx = np.linspace(xmin, xmax, n+1)
    ny = np.linspace(ymin, ymax, n+1)
    half = n//2
    vertex_ids, vertices = {}, []
    for j, y in enumerate(ny):
        for i, x in enumerate(nx):
            if i <= half or j <= half:
                vertex_ids[i, j] = len(vertices)
                vertices.append((x, y))
    cells = []
    for j in range(n):
        for i in range(n if j < half else half):
            a, b, c, d = (vertex_ids[k] for k in ((i, j), (i+1, j), (i+1, j+1), (i, j+1)))
            if (i+j) % 2 == 0:
                cells.extend(((a, b, c), (a, c, d)))
            else:
                cells.extend(((a, b, d), (b, c, d)))

    logical_sides = (
        [((i, 0), (i+1, 0)) for i in range(n)],
        [((n, j), (n, j+1)) for j in range(half)],
        [((i+1, half), (i, half)) for i in range(half, n)],
        [((half, j), (half, j+1)) for j in range(half, n)],
        [((i+1, n), (i, n)) for i in range(half)],
        [((0, j+1), (0, j)) for j in range(n)],
    )
    boundary = [(attr, vertex_ids[a], vertex_ids[b])
                for attr, side in enumerate(logical_sides, 1) for a, b in side]
    mesh = TriangleMesh(np.asarray(vertices), np.asarray(cells), np.asarray(boundary))
    if fault == "translated_domain":
        mesh.vertices[:, 0] += 0.125*(xmax-xmin)
    elif fault == "reversed_notch":
        mesh.vertices[:, 1] = ymin + (ymax-mesh.vertices[:, 1])
        mesh.cells = mesh.cells[:, [0, 2, 1]]
        mesh.boundary = mesh.boundary[:, [0, 2, 1]]
    elif fault == "wrong_boundary_tag":
        tags = mesh.boundary[:, 0]
        swapped = (tags == 3) | (tags == 4)
        tags[swapped] = 7-tags[swapped]
    return mesh


def write_mesh(path, mesh):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"MFEM mesh v1.0\n\ndimension\n2\n\nelements\n{len(mesh.cells)}\n")
        for a, b, c in mesh.cells:
            stream.write(f"1 2 {a} {b} {c}\n")
        stream.write(f"\nboundary\n{len(mesh.boundary)}\n")
        for attribute, a, b in mesh.boundary:
            stream.write(f"{attribute} 1 {a} {b}\n")
        stream.write(f"\nvertices\n{len(mesh.vertices)}\n2\n")
        for x, y in mesh.vertices:
            stream.write(f"{x:.17g} {y:.17g}\n")


def read_mesh(path):
    lines = [line.partition("#")[0].strip() for line in path.read_text(encoding="ascii").splitlines()]
    lines = [line for line in lines if line]

    def section(name, start, dtype, columns):
        line = lines.index(name)
        count = int(lines[line+1])
        values = np.asarray([item.split() for item in lines[line+start:line+start+count]], dtype=dtype)
        if values.shape != (count, columns):
            raise ValueError(f"Unexpected {name} format")
        return values

    if lines[lines.index("dimension")+1] != "2" or lines[lines.index("vertices")+2] != "2":
        raise ValueError("Expected a two-dimensional straight-sided triangular mesh")
    vertices = section("vertices", 3, float, 2)
    cells = section("elements", 2, int, 5)
    edges = section("boundary", 2, int, 4)
    if not (np.all(cells[:, :2] == (1, 2)) and np.all(edges[:, 1] == 1) and np.isfinite(vertices).all()):
        raise ValueError("Expected finite vertices, material-1 triangles and straight boundary segments")
    if np.any(cells[:, 2:] < 0) or np.any(cells[:, 2:] >= len(vertices)) or np.any(edges[:, 2:] < 0) or np.any(edges[:, 2:] >= len(vertices)):
        raise ValueError("Mesh references nonexistent vertices")
    return TriangleMesh(vertices, cells[:, 2:], edges[:, [0, 2, 3]])


def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]


def check_l(mesh, domain, n):
    """Check the exported mesh against the domain and level, without the generator."""
    xmin, xmax, ymin, ymax = domain
    lo = np.array([xmin, ymin])
    hi = np.array([xmax, ymax])
    span = hi-lo
    normalized = (mesh.vertices-lo)/span
    tol = 2e-11
    if not np.allclose(normalized.min(axis=0), 0, atol=tol, rtol=0) or not np.allclose(normalized.max(axis=0), 1, atol=tol, rtol=0):
        raise ValueError("Bounding box differs from the requested L domain")
    if np.any(np.all(normalized > 0.5+tol, axis=1)):
        raise ValueError("The upper-right cutout contains vertices")
    nvertices = (n+1)**2 - (n//2)**2
    if len(mesh.vertices) != nvertices or len(mesh.cells) != 3*n*n//2:
        raise ValueError("Mesh does not match the requested uniform refinement level")
    lattice = np.rint(n*normalized).astype(int)
    if not np.allclose(normalized, lattice/n, atol=tol, rtol=0) or len(np.unique(lattice, axis=0)) != nvertices:
        raise ValueError("Vertex lattice is inconsistent with the requested grid family")

    tri = normalized[mesh.cells]
    cell_grid = lattice[mesh.cells]
    if np.any(np.ptp(cell_grid, axis=1) != 1):
        raise ValueError("An element crosses a uniform grid cell")
    squares, ntri = np.unique(cell_grid.min(axis=1), axis=0, return_counts=True)
    if np.any(np.all(squares >= n//2, axis=1)) or np.any(ntri != 2):
        raise ValueError("Triangulation must cover exactly the three retained quadrants")
    twice_area = cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    if not np.allclose(twice_area, 1/n**2, atol=0, rtol=2e-9):
        raise ValueError("Triangle orientation or area is invalid")
    area_ratio = float(twice_area.sum()/2)
    if abs(area_ratio-0.75) > tol:
        raise ValueError("Area differs from the three-quadrant domain")

    directed = mesh.cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    keys, first, counts = np.unique(np.sort(directed, axis=1), axis=0, return_index=True, return_counts=True)
    if np.any(counts > 2):
        raise ValueError("Non-manifold triangle edge")
    # A valid interior edge is traversed in opposite directions by its two owners.
    _, oriented_counts = np.unique(directed, axis=0, return_counts=True)
    if np.any(oriented_counts != 1):
        raise ValueError("Elements overlap or have inconsistent orientation")
    boundary_keys = {tuple(key): i for key, i in zip(keys[counts == 1], first[counts == 1])}
    requested_edges = [tuple(key) for key in np.sort(mesh.boundary[:, 1:], axis=1)]
    if len(requested_edges) != len(boundary_keys) or set(requested_edges) != set(boundary_keys):
        raise ValueError("Boundary segments do not match the single-owner element edges")
    owners = np.array([boundary_keys[key] for key in requested_edges])
    oriented = directed[owners]
    outgoing = dict(oriented)
    incoming = dict(oriented[:, ::-1])
    if len(outgoing) != len(oriented) or outgoing.keys() != incoming.keys():
        raise ValueError("Boundary does not have consistent vertex incidence")
    visited = set()
    start = int(oriented[0, 0])
    current = start
    while current not in visited:
        visited.add(current)
        current = outgoing[current]
    if current != start or len(visited) != len(oriented):
        raise ValueError("Expected one closed L-shaped boundary component")

    tangent = mesh.vertices[oriented[:, 1]] - mesh.vertices[oriented[:, 0]]
    lengths = np.linalg.norm(tangent, axis=1)
    normal = tangent[:, [1, 0]]/lengths[:, None]
    normal[:, 1] *= -1
    endpoints = normalized[oriented]
    tags = mesh.boundary[:, 0]
    rules = ((1, 0.0, 0.0, 1.0), (0, 1.0, 0.0, 0.5), (1, 0.5, 0.5, 1.0),
             (0, 0.5, 0.5, 1.0), (1, 1.0, 0.0, 0.5), (0, 0.0, 0.0, 1.0))
    side_lengths = {}
    if set(tags) != set(range(1, len(SIDES)+1)):
        raise ValueError("Missing or unknown boundary attribute")
    for tag, (side, rule, expected_normal) in enumerate(zip(SIDES, rules, NORMALS), 1):
        axis, location, low, high = rule
        select = tags == tag
        other = endpoints[select, :, 1-axis]
        length = float(lengths[select].sum())
        if (not np.allclose(endpoints[select, :, axis], location, atol=tol, rtol=0)
                or np.any(other < low-tol) or np.any(other > high+tol)
                or not np.allclose(normal[select], expected_normal, atol=tol, rtol=0)
                or not np.isclose(length/span[1-axis], high-low, atol=tol, rtol=0)):
            raise ValueError(f"Geometry, length, outward normal or attribute mismatch on {side}")
        side_lengths[side] = length

    turns = {}
    for vertex in outgoing:
        before = normalized[vertex]-normalized[incoming[vertex]]
        after = normalized[outgoing[vertex]]-normalized[vertex]
        turn = float(cross(before, after))
        if abs(turn) > tol:
            turns[tuple(np.rint(2*normalized[vertex]).astype(int))] = -1 if turn < 0 else 1
    if turns != {(0, 0): 1, (2, 0): 1, (2, 1): 1, (1, 1): -1, (1, 2): 1, (0, 2): 1}:
        raise ValueError("The six corners or the 270-degree reentrant corner are misplaced")
    evidence = {"area": area_ratio*float(span.prod()), "bounding_box": [xmin, xmax, ymin, ymax],
                "boundary_lengths": side_lengths, "boundary_components": 1,
                "corner_count": len(turns), "reentrant_corner": list(lo+span*0.5),
                "reentrant_interior_angle_degrees": 270, "elements": len(mesh.cells),
                "vertices": len(mesh.vertices)}
    return CheckedGeometry(owners//3, normal, evidence)


def check_refinement(coarse, fine, domain, n):
    """Verify that every coarse edge is represented by two fine half-edges."""
    xmin, xmax, ymin, ymax = domain
    lo, span = np.array([xmin, ymin]), np.array([xmax-xmin, ymax-ymin])

    def edges(mesh):
        lattice = np.rint(n*(mesh.vertices-lo)/span).astype(int)
        pairs = mesh.cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        return {tuple(sorted((tuple(lattice[i]), tuple(lattice[j])))) for i, j in pairs}

    fine_edges = edges(fine)
    coarse_edges = edges(coarse)
    if len(fine.cells) != 4*len(coarse.cells):
        raise ValueError("Uniform refinement did not split each coarse triangle into four")
    for a, b in coarse_edges:
        middle = ((a[0]+b[0])//2, (a[1]+b[1])//2)
        if (a, middle) not in fine_edges or (middle, b) not in fine_edges:
            raise ValueError("Mesh family is not nested along a coarse edge")
    return len(coarse_edges)

