"""Rectangular Dirichlet AMR qualification on a smooth localized manufactured field."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

sys.dont_write_bytecode = True

from manufactured import gauss
from run import ROOT, build, create_mesh, execute, toolchain, write_json
from boundary_study import hash_archive

CENTER = np.array([0.34, 0.61])
MIXED_CENTER = np.array([0.94, 0.92])
GRAD_CORNERS = ((0, 1), (1, 2), (2, 3), (3, 0))


def exact_source(x, y, mixed=False, l_shape=False):
    center = (
        np.array([0.46, 0.46] if mixed else [0.5, 0.5])
        if l_shape
        else MIXED_CENTER
        if mixed
        else CENTER
    )
    dx, dy = x - center[0], y - center[1]
    q = 140 * (dx**2 + dy**2)
    exact = np.exp(-q)
    f = 560 * (1 - q)
    if mixed:
        f = f * (1 + 0.3 * x + 0.2 * y) + 280 * (0.3 * dx + 0.2 * dy)
    return exact, f * exact


def basis(x, y):
    return np.array([(1 - x) * (1 - y), x * (1 - y), x * y, (1 - x) * y])


class LeafGrid:
    def __init__(self, path, l_shape=False):
        self.l_shape = l_shape
        raw = np.loadtxt(path, ndmin=2).reshape(-1, 4, 3)
        self.lo, self.h = raw[:, 0, :2], raw[:, 2, 0] - raw[:, 0, 0]
        expected = self.lo[:, None, :] + self.h[:, None, None] * np.array(
            [[0, 0], [1, 0], [1, 1], [0, 1]]
        )
        if np.any(self.h <= 0) or not np.array_equal(raw[:, :, :2], expected):
            raise ValueError("Expected positively oriented dyadic squares")
        self.nodes, inv = np.unique(
            raw[:, :, :2].reshape(-1, 2), axis=0, return_inverse=True
        )
        self.cells = inv.reshape(-1, 4)
        self.field = raw[:, :, 2]
        self.u = np.empty(len(self.nodes))
        self.u[inv.ravel()] = self.field.ravel()
        if not np.array_equal(self.u[self.cells], self.field):
            raise ValueError("Inconsistent nodal field")
        self.width = round(1 / self.h.min())
        self.lattice = np.rint(self.nodes * self.width).astype(int)
        if (
            not np.array_equal(self.nodes, self.lattice / self.width)
            or self.width > 2048
            or np.any(self.lattice < 0)
            or np.any(self.lattice > self.width)
        ):
            raise ValueError("Leaf geometry outside the supported lattice")
        self.index = {tuple(p): i for i, p in enumerate(self.lattice)}
        self.owner = np.full((self.width, self.width), -1, dtype=int)
        for i, (a, b, c, d) in enumerate(self.lattice[self.cells]):
            tile = self.owner[a[0] : c[0], a[1] : c[1]]
            if np.any(tile >= 0):
                raise ValueError("Overlapping leaf cells")
            tile[:] = i
        keep = np.ones_like(self.owner, dtype=bool)
        if l_shape:
            keep[self.width // 2 :, self.width // 2 :] = False
        if np.any(self.owner[~keep] >= 0):
            raise ValueError("The refined mesh occupies the removed quadrant")
        if np.any(self.owner[keep] < 0):
            raise ValueError("Gap or crack in leaf coverage")

    def faces(self):
        for axis in (0, 1):
            owner = self.owner if axis == 0 else self.owner.T
            p, q = np.nonzero(
                (owner[:-1] != owner[1:]) & (owner[:-1] >= 0) & (owner[1:] >= 0)
            )
            first, second = owner[p, q], owner[p + 1, q]
            normal_coordinate, tangent_coordinate = (
                (p + 1) / self.width,
                (q + 0.5) / self.width,
            )
            yield axis, first, second, normal_coordinate, tangent_coordinate

    def hanging(self):
        constraints = {}
        for a, b in self.cells[:, GRAD_CORNERS].reshape(-1, 2):
            total = self.lattice[a] + self.lattice[b]
            if np.any(total % 2):
                continue
            mid = self.index.get(tuple(total // 2))
            if mid is not None:
                ends = tuple(sorted((a, b)))
                if mid in constraints and ends != constraints[mid]:
                    raise ValueError("Ambiguous hanging node")
                constraints[mid] = ends
        return constraints


def indicator(grid, f_squared, mixed=False):
    """Squared residual indicator for Q1 on square leaves."""
    eta = grid.h**2 * f_squared
    v = grid.field
    for axis, a, b, norm, tang in grid.faces():

        def derivative(ids, coordinate):
            t = (coordinate - grid.lo[ids, 1 - axis]) / grid.h[ids]
            u = v[ids]
            low, high = (
                (u[:, 1] - u[:, 0], u[:, 2] - u[:, 3])
                if axis == 0
                else (u[:, 3] - u[:, 0], u[:, 2] - u[:, 1])
            )
            return ((1 - t) * low + t * high) / grid.h[ids]

        offset = 1 / (2 * math.sqrt(3) * grid.width)
        jumps = []
        for d in (-offset, offset):
            jac = (
                (
                    1 + 0.3 * norm + 0.2 * (tang + d)
                    if axis == 0
                    else 1 + 0.3 * (tang + d) + 0.2 * norm
                )
                if mixed
                else 1.0
            )
            jumps.append(
                (jac * (derivative(a, tang + d) - derivative(b, tang + d))) ** 2
            )
        jump_total = (
            0.25 * np.minimum(grid.h[a], grid.h[b]) * (jumps[0] + jumps[1]) / grid.width
        )
        np.add.at(eta, a, jump_total)
        np.add.at(eta, b, jump_total)
    return eta


def mark(eta):
    order = np.lexsort((np.arange(len(eta)), -eta))
    count = np.searchsorted(np.cumsum(eta[order]), 0.5 * eta.sum()) + 1
    cap = max(1, len(eta) // 4)
    return order[: min(cap, count)]


def check_marks(eta, marks):
    # Independently verify that the submitted list is the largest-first minimal prefix.
    marks = np.asarray(marks, dtype=int)
    if (
        not len(marks)
        or len(set(marks)) != len(marks)
        or np.any(marks < 0)
        or np.any(marks >= len(eta))
    ):
        return False
    cap = max(1, len(eta) // 4)
    order = sorted(range(len(eta)), key=lambda i: (-eta[i], i))
    covered = float(eta[marks].sum())
    return (
        len(marks) <= cap
        and list(marks) == order[: len(marks)]
        and (covered >= 0.5 * eta.sum() or len(marks) == cap)
        and (len(marks) == 1 or covered - eta[marks[-1]] < 0.5 * eta.sum())
    )


def quadrature(grid, mixed=False):
    v, h = grid.field, grid.h
    residual = np.zeros_like(v)
    load = np.zeros_like(v)
    f2, err2 = np.zeros_like(h), np.zeros_like(h)
    points, weights = gauss(10)
    for x, wx in zip(points, weights):
        for y, wy in zip(points, weights):
            p = grid.lo + h[:, None] * [x, y]
            exact, f = exact_source(*p.T, mixed, grid.l_shape)
            shape = basis(x, y)
            gx = np.array([y - 1, 1 - y, y, -y])
            gy = np.array([x - 1, -x, x, 1 - x])
            weight = wx * wy
            physical = weight * h * h
            load += (physical * f)[:, None] * shape
            dx, dy = v @ gx, v @ gy
            a = 1 + 0.3 * p[:, 0] + 0.2 * p[:, 1] if mixed else 1.0
            residual += (weight * np.broadcast_to(a, dx.shape))[:, None] * (
                dx[:, None] * gx + dy[:, None] * gy
            )
            if mixed:
                f = f + (0.3 * dx + 0.2 * dy) / h
            err2 += physical * (v @ shape - exact) ** 2
            f2 += physical * f * f
    return residual, load, f2, err2


def check_boundary(grid, segments, mixed=False):
    if grid.l_shape:
        return check_l_boundary(grid, segments, mixed)
    lines = {tag: [] for tag in range(1, 5)}
    for row in segments:
        tag, *coords = row
        first, second = np.asarray(coords).reshape(2, 2)
        axis = 1 if tag in (1, 3) else 0
        hold = 0 if tag in (1, 4) else 1
        if int(tag) not in lines or first[axis] != hold or second[axis] != hold:
            raise ValueError("Invalid boundary attribute or segment")
        lines[int(tag)].append(sorted((first[1 - axis], second[1 - axis])))
    for pieces in lines.values():
        pieces.sort()
        if (
            not pieces
            or pieces[0][0] != 0
            or pieces[-1][1] != 1
            or any(a >= b for a, b in pieces)
        ):
            raise ValueError("Boundary side is incomplete")
        if any(a[1] != b[0] for a, b in zip(pieces, pieces[1:])):
            raise ValueError("Boundary has overlap or a missing segment")
    for tag, axis, coordinate in ((1, 1, 0), (2, 0, 1), (3, 1, 1), (4, 0, 0)):
        side = (
            grid.lo[:, axis] == 0 if coordinate == 0 else grid.lo[:, axis] + grid.h == 1
        )
        starts = grid.lo[side, 1 - axis]
        expected = sorted(zip(starts, starts + grid.h[side]))
        if lines[tag] != [list(pair) for pair in expected]:
            raise ValueError("Boundary segments do not match the adjacent leaves")
    prescribed = (grid.nodes.min(axis=1) == 0) | (grid.nodes.max(axis=1) == 1)
    if mixed:
        prescribed = grid.nodes.min(axis=1) == 0
    error = np.max(
        abs(grid.u[prescribed] - exact_source(*grid.nodes[prescribed].T, mixed)[0])
    )
    if error > 2e-12:
        raise ValueError("Dirichlet nodal data failed verification")
    return prescribed, float(error)


# attribute, fixed axis and coordinate, tangential interval, domain is on low side
L_SIDES = (
    (1, 1, 0.0, 0.0, 1.0, False),
    (2, 0, 1.0, 0.0, 0.5, True),
    (3, 1, 0.5, 0.5, 1.0, True),
    (4, 0, 0.5, 0.5, 1.0, True),
    (5, 1, 1.0, 0.0, 0.5, True),
    (6, 0, 0.0, 0.0, 1.0, False),
)


def make_mesh(path, n, l_shape):
    if not l_shape:
        create_mesh(path, [0, 1, 0, 1], n)
        return
    from l_mesh import generate_l

    mesh = generate_l([0, 1, 0, 1], n)
    vertices = {tuple(point): i for i, point in enumerate(mesh.vertices)}
    cells = []
    for j in range(n):
        for i in range(n if j < n // 2 else n // 2):
            cells.append(
                [
                    vertices[x / n, y / n]
                    for x, y in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
                ]
            )
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"MFEM mesh v1.0\n\ndimension\n2\n\nelements\n{len(cells)}\n")
        for a, b, c, d in cells:
            stream.write(f"1 3 {a} {b} {c} {d}\n")
        stream.write(f"\nboundary\n{len(mesh.boundary)}\n")
        for tag, a, b in mesh.boundary:
            stream.write(f"{tag} 1 {a} {b}\n")
        stream.write(f"\nvertices\n{len(mesh.vertices)}\n2\n")
        for x, y in mesh.vertices:
            stream.write(f"{x:.17g} {y:.17g}\n")


def check_l_boundary(grid, segments, mixed=False):
    if set(segments[:, 0]) != set(range(1, 7)):
        raise ValueError("An L boundary attribute is missing or unexpected")
    pairs = [(tuple(r[1:3]), tuple(r[3:5])) for r in segments]
    outgoing = dict(pairs)
    incoming = {b: a for a, b in pairs}
    if len(outgoing) != len(pairs) or set(outgoing) != set(incoming):
        raise ValueError("L boundary segments do not form a closed oriented cycle")
    turns = {}
    for vertex, next_vertex in outgoing.items():
        back = np.asarray(vertex) - incoming[vertex]
        forward = np.asarray(next_vertex) - vertex
        cross = back[0] * forward[1] - back[1] * forward[0]
        if cross:
            if back @ forward != 0:
                raise ValueError("A corner lost its right-angle geometry")
            turns[vertex] = int(np.sign(cross))
    expected_turns = {
        (0.0, 0.0): 1,
        (1.0, 0.0): 1,
        (1.0, 0.5): 1,
        (0.5, 0.5): -1,
        (0.5, 1.0): 1,
        (0.0, 1.0): 1,
    }
    area = sum(a[0] * b[1] - a[1] * b[0] for a, b in pairs) / 2
    if turns != expected_turns or area != 0.75:
        raise ValueError("L corner turning signs or signed area changed")
    prescribed = np.zeros(len(grid.nodes), dtype=bool)
    for tag, axis, location, low, high, low_side in L_SIDES:
        ends = segments[segments[:, 0] == tag, 1:].reshape(-1, 2, 2)
        actual = sorted(tuple(p) for p in np.sort(ends[:, :, 1 - axis], axis=1))
        if (
            not np.all(ends[:, :, axis] == location)
            or actual[0][0] != low
            or actual[-1][1] != high
        ):
            raise ValueError(f"Boundary {tag} altered its geometry")
        starts = grid.lo[:, 1 - axis]
        on_side = (
            grid.lo[:, axis] + grid.h if low_side else grid.lo[:, axis]
        ) == location
        inside = (starts >= low) & (starts + grid.h <= high)
        expected = sorted(
            zip(starts[on_side & inside], (starts + grid.h)[on_side & inside])
        )
        if actual != expected or any(a[1] != b[0] for a, b in zip(actual, actual[1:])):
            raise ValueError(
                f"Boundary {tag} has an overlap, gap or unsynchronized refinement"
            )
        if mixed and tag in (3, 4):
            continue
        prescribed |= (
            (grid.nodes[:, axis] == location)
            & (grid.nodes[:, 1 - axis] >= low)
            & (grid.nodes[:, 1 - axis] <= high)
        )
    error = float(
        np.max(
            abs(
                grid.u[prescribed]
                - exact_source(*grid.nodes[prescribed].T, mixed=mixed, l_shape=True)[0]
            )
        )
    )
    if error > 2e-12:
        raise ValueError("L Dirichlet value changed")
    return prescribed, error


def natural_leaves(grid, axis):
    limit = 0.5 if grid.l_shape else 1.0
    side = grid.lo[:, axis] + grid.h == limit
    if grid.l_shape:
        side &= grid.lo[:, 1 - axis] >= 0.5
    return np.flatnonzero(side)


def natural_terms(grid, fault=None):
    stiffness = np.zeros_like(grid.field)
    load = np.zeros_like(grid.field)
    indicator_parts = {}
    boundary_norms = {}
    signed = {}
    points, weights = gauss(10)
    for name, axis, beta in (("neumann", 0, 0.0), ("robin", 1, 0.8)):
        cells = natural_leaves(grid, axis)
        h = grid.h[cells]
        u = grid.field[cells]
        squares = np.zeros_like(h)
        defects = np.zeros_like(h)
        for t, w in zip(points, weights):
            x, y = (1, t) if axis == 0 else (t, 1)
            p = grid.lo[cells] + h[:, None] * [x, y]
            exact, _ = exact_source(*p.T, True, grid.l_shape)
            a = 1 + 0.3 * p[:, 0] + 0.2 * p[:, 1]
            trace = basis(x, y)
            normal_derivative = (
                ((1 - t) * (u[:, 1] - u[:, 0]) + t * (u[:, 2] - u[:, 3])) / h
                if axis == 0
                else ((1 - t) * (u[:, 3] - u[:, 0]) + t * (u[:, 2] - u[:, 1])) / h
            )
            flux = a * normal_derivative
            g = (
                -280
                * (p[:, axis] - (0.46 if grid.l_shape else MIXED_CENTER[axis]))
                * a
                * exact
                + beta * exact
            )
            robin = beta * (u @ trace)
            load[cells] += (w * h * g)[:, None] * trace
            stiffness[cells] += (w * h * robin)[:, None] * trace
            if fault == "reversed_normal":
                flux = -flux
            if fault == "neumann_sign" and name == "neumann":
                g = -g
            if fault == "robin_sign" and name == "robin":
                robin = -robin
            d = g - flux - robin
            defects += w * h * d
            squares += w * h * d * d
        part = np.zeros(len(grid.h))
        part[cells] = h * squares
        if fault == f"omit_{name}":
            part[:] = 0.0
        if fault == "wrong_boundary_weight":
            part *= 2.0
        indicator_parts[name] = part
        boundary_norms[name] = float(np.linalg.norm(np.sqrt(squares)))
        signed[name] = defects
    return stiffness, load, indicator_parts, boundary_norms, signed


def independent_constraints(grid, native, residual, load, boundary):
    constraints = grid.hanging()
    if native["true_dofs"] != len(grid.nodes) - len(constraints):
        raise ValueError("Geometric and native true DOF counts differ")
    max_error = max(
        (
            abs(grid.u[m] - 0.5 * (grid.u[a] + grid.u[b]))
            for m, (a, b) in constraints.items()
        ),
        default=0.0,
    )
    if max_error > 2e-12:
        raise ValueError("Hanging-node value violates interpolation")
    rr = np.bincount(
        grid.cells.ravel(), weights=(residual - load).ravel(), minlength=len(grid.nodes)
    )
    bb = np.bincount(
        grid.cells.ravel(), weights=load.ravel(), minlength=len(grid.nodes)
    )

    @lru_cache(maxsize=None)
    def expand(i):
        if i not in constraints:
            return ((i, 1.0),)
        a, b = constraints[i]
        return tuple((j, w / 2) for end in (a, b) for j, w in expand(end))

    for i in constraints:
        for j, w in expand(i):
            rr[j] += w * rr[i]
            bb[j] += w * bb[i]
    free = ~boundary
    free[list(constraints)] = False
    relative = float(np.linalg.norm(rr[free])) / (float(np.linalg.norm(bb[free])) or 1)
    if relative > 2e-8:
        raise ValueError(f"Independent constrained residual failed: {relative:.4g}")
    return len(constraints), float(max_error), relative


def check_refinement(old, new, transferred, marks):
    if not np.array_equal(new.cells, transferred.cells) or not np.array_equal(
        new.nodes, transferred.nodes
    ):
        raise ValueError("Transferred field and refined mesh differ")
    center = new.lo + new.h[:, None] / 2
    parent = old.owner[tuple((center * old.width).astype(int).T)]
    children = np.bincount(parent, minlength=len(old.h))
    if np.any(children[marks] != 4) or np.any((children != 1) & (children != 4)):
        raise ValueError("Marked cell failed to split or a leaf split more than once")
    expected = set(map(int, marks))
    adjacency = []
    for _, left, right, _, _ in old.faces():
        adjacency.extend(zip(left, right))
    changed = True
    while changed:
        before = len(expected)
        for a, b in adjacency:
            if a in expected and old.h[b] > old.h[a]:
                expected.add(b)
            if b in expected and old.h[a] > old.h[b]:
                expected.add(a)
        changed = len(expected) != before
    if expected != set(np.flatnonzero(children == 4)):
        raise ValueError("Unexpected split outside the marked set and 2:1 closure")
    x, y = (
        (new.nodes[new.cells] - old.lo[parent, None, :]) / old.h[parent, None, None]
    ).transpose(2, 0, 1)
    if np.any(x < 0) or np.any(x > 1) or np.any(y < 0) or np.any(y > 1):
        raise ValueError("Refined cells cross parent boundaries")
    interpolated = np.einsum("ijk,ji->jk", basis(x, y), old.field[parent])
    trouble = float(np.max(abs(interpolated - transferred.field)))
    if trouble > 2e-12:
        raise ValueError("Transferred values differ from the coarse Q1 solution")
    return trouble, int(np.sum(children == 4) - len(marks))


def solve_level(path, cmd, native_env, mixed=False, l_shape=False):
    path.mkdir()
    wall = execute(cmd, path, path / "native.log", env=native_env)
    start = time.perf_counter()
    grid = LeafGrid(path / "cells.dat", l_shape)
    native = json.loads((path / "native.json").read_text())
    if not native["converged"]:
        raise ValueError("Native solve failed to converge")
    boundary, dirichlet = check_boundary(
        grid, np.loadtxt(path / "boundary.dat", ndmin=2), mixed
    )
    residual, load, f2, err2 = quadrature(grid, mixed)
    parts, norms = {}, {}
    if mixed:
        stiff, face_load, parts, norms, _ = natural_terms(grid)
        residual += stiff
        load += face_load
    hangs, interp, rel = independent_constraints(grid, native, residual, load, boundary)
    verify_seconds = time.perf_counter() - start
    start = time.perf_counter()
    base = indicator(grid, f2, mixed)
    eta = base + sum(parts.values())
    indicator_seconds = time.perf_counter() - start
    data = {
        **native,
        "elements": len(grid.cells),
        "hanging_nodes": hangs,
        "hanging_max_abs": interp,
        "boundary_max_abs": dirichlet,
        "independent_relative_residual": rel,
        "true_l2": math.sqrt(err2.sum()),
        "indicator": math.sqrt(eta.sum()),
        "natural_l2": norms,
        "natural_targets_met": max(norms.values(), default=0) <= 0.35,
        "boundary_indicator_squared": {key: float(v.sum()) for key, v in parts.items()},
        "native_wall_s": wall,
        "verify_wall_s": verify_seconds,
        "indicator_wall_s": indicator_seconds,
    }
    np.savetxt(
        path / "indicator.dat",
        np.column_stack((grid.lo, grid.h, eta, err2)),
        fmt="%.17g",
    )
    if mixed:
        np.savetxt(
            path / "indicator_components.dat",
            np.column_stack((base, parts["neumann"], parts["robin"])),
            fmt="%.17g",
        )
    if l_shape:
        constraints = grid.hanging()
        nodes = grid.nodes
        np.savetxt(
            path / "hanging_constraints.dat",
            np.array(
                [
                    [mid, a, b, 0.5, 0.5, *nodes[mid]]
                    for mid, (a, b) in sorted(constraints.items())
                ]
            ).reshape(-1, 7),
            fmt="%.17g",
            header="slave master_a master_b weight_a weight_b slave_x slave_y",
        )
        data["hanging_near_corner"] = sum(
            1 for i in constraints if np.linalg.norm(nodes[i] - 0.5) <= 0.25
        )
    if l_shape:
        data["geometry"] = {
            "area": float(np.sum(grid.h**2)),
            "bbox": [0, 1, 0, 1],
            "reentrant_corner": [0.5, 0.5],
            "interior_angle_degrees": 270,
            "boundary_lengths": [1, 0.5, 0.5, 0.5, 0.5, 1],
        }
    return grid, eta, data


def qualified_index(rows, target, budget):
    return next(
        (
            i
            for i, r in enumerate(rows)
            if r["true_dofs"] <= budget
            and r["true_l2"] <= target
            and r.get("natural_targets_met", True)
        ),
        None,
    )


def controls(out, adaptive, target):
    import copy

    root = out / "negative_controls"
    root.mkdir()
    good = LeafGrid(out / "adaptive-0" / "cells.dat")
    fine = LeafGrid(out / "adaptive-1" / "cells.dat")
    transferred = LeafGrid(out / "adaptive-1" / "transferred.dat")
    eta = np.loadtxt(out / "adaptive-0" / "indicator.dat")[:, 3]
    marks = np.loadtxt(out / "adaptive-0" / "marks.dat", dtype=int, ndmin=1)
    cells = np.loadtxt(out / "adaptive-1" / "boundary.dat", ndmin=2)
    result = {}

    def rejected(name, callback):
        try:
            callback()
        except ValueError as error:
            result[name] = str(error)
            return
        raise ValueError(f"Fault escaped verification: {name}")

    muted = eta.copy()
    muted[np.argmax(eta)] = 0.0
    np.savetxt(root / "omitted_indicator.dat", muted)
    _, _, f2, _ = quadrature(good)
    if np.array_equal(muted, indicator(good, f2)):
        raise ValueError("Omitted indicator escaped independent recomputation")
    result["indicator_omits_peak"] = "independent volume and jump recomputation"
    if check_marks(eta, np.array([np.argmin(eta)])):
        raise ValueError("Wrong marking escaped verification")
    result["wrong_marks"] = "largest-first minimum prefix"
    rejected(
        "marked_cell_not_refined", lambda: check_refinement(good, good, good, marks)
    )
    rejected(
        "unjustified_split",
        lambda: check_refinement(good, fine, transferred, np.empty(0, dtype=int)),
    )
    bad = copy.deepcopy(fine)
    hanging = next(iter(bad.hanging()))
    bad.u[hanging] += 0.125
    residual, load, _, _ = quadrature(fine)
    boundary, _ = check_boundary(fine, cells)
    rejected(
        "broken_hanging_constraint",
        lambda: independent_constraints(bad, adaptive[1], residual, load, boundary),
    )
    bad_transfer = copy.deepcopy(transferred)
    bad_transfer.field[0, 0] += 0.125
    rejected(
        "corrupt_transfer", lambda: check_refinement(good, fine, bad_transfer, marks)
    )
    np.savetxt(root / "missing_boundary.dat", cells[1:])
    rejected("unsynchronized_boundary", lambda: check_boundary(fine, cells[1:]))
    if qualified_index(adaptive, target, 81) is not None:
        raise ValueError("Budget check accepted an unqualified result")
    result["false_budget_success"] = "DOF budget independently checked before selection"
    write_json(root / "verdicts.json", result)
    return result


def independent_natural_indicator(grid):
    """Reconstruct signed face residual moments and weighted face indicators."""
    parts, moments = {}, {}
    points, weights = gauss(14)
    for name, axis, beta in (("neumann", 0, 0.0), ("robin", 1, 0.8)):
        e = natural_leaves(grid, axis)
        h, values = grid.h[e], grid.field[e]
        if axis == 0:
            trace_nodes = values[:, [1, 2]]
            opposite = values[:, [0, 3]]
        else:
            trace_nodes = values[:, [3, 2]]
            opposite = values[:, [0, 1]]
        samples = grid.lo[e, 1 - axis, None] + h[:, None] * points
        limit = 0.5 if grid.l_shape else 1.0
        x, y = (limit, samples) if axis == 0 else (samples, limit)
        cx, cy = (0.46, 0.46) if grid.l_shape else (0.94, 0.92)
        exact = np.exp(-140 * ((x - cx) ** 2 + (y - cy) ** 2))
        diffusion = 1 + 0.3 * x + 0.2 * y
        exact_flux = -280 * ((x - cx) if axis == 0 else (y - cy)) * diffusion * exact
        weights_1d = np.vstack((1 - points, points))
        actual_flux = diffusion * ((trace_nodes - opposite) @ weights_1d) / h[:, None]
        signed = exact_flux - actual_flux + beta * (exact - trace_nodes @ weights_1d)
        term = np.zeros(len(grid.h))
        term[e] = h * h * (signed**2 @ weights)
        parts[name], moments[name] = term, h * (signed @ weights)
    return parts, moments


def qualify_boundary_marking(out, adaptive, inject, l_shape=False):
    levels = []
    active_example = None
    for i, row in enumerate(adaptive):
        path = out / f"adaptive-{i}"
        grid = LeafGrid(path / "cells.dat", l_shape)
        base, nterm, rterm = np.loadtxt(path / "indicator_components.dat", ndmin=2).T
        parts, signed = independent_natural_indicator(grid)
        np.testing.assert_allclose(nterm, parts["neumann"], rtol=2e-10, atol=2e-13)
        np.testing.assert_allclose(rterm, parts["robin"], rtol=2e-10, atol=2e-13)
        total = base + nterm + rterm
        marks = np.loadtxt(path / "marks.dat", dtype=int, ndmin=1)
        if not check_marks(total, marks):
            raise ValueError("Archived marks do not follow the complete indicator")
        ablation = {
            name: len(set(marks) ^ set(mark(total - term)))
            for name, term in parts.items()
        }
        by_edge = {
            name: len(set(marks) & set(natural_leaves(grid, axis)))
            for name, axis in (("neumann", 0), ("robin", 1))
        }
        if (
            i + 1 < len(adaptive)
            and active_example is None
            and max(by_edge.values()) > 0
        ):
            active_example = (grid, i, marks)
        levels.append(
            {
                "level": i,
                "changed_marks_after_omission": ablation,
                "marked_natural_edge_leaves": by_edge,
                "natural_indicator_fraction": float(
                    (nterm.sum() + rterm.sum()) / total.sum()
                ),
                "indicator_to_true_l2": row["indicator"] / row["true_l2"],
            }
        )
    if inject and not all(
        any(r["changed_marks_after_omission"][name] > 0 for r in levels)
        for name in ("neumann", "robin")
    ):
        raise ValueError(
            "The qualification trajectory did not demonstrate both boundary contributions changing a mark"
        )
    negative = {}
    if inject:
        grid = LeafGrid(out / "adaptive-0" / "cells.dat", l_shape)
        parts, signed = independent_natural_indicator(grid)
        for fault in (
            "omit_neumann",
            "omit_robin",
            "reversed_normal",
            "neumann_sign",
            "robin_sign",
            "wrong_boundary_weight",
        ):
            _, _, candidate, _, candidate_signed = natural_terms(grid, fault=fault)
            difference = math.sqrt(
                sum(
                    float(np.linalg.norm(parts[k] - v)) ** 2
                    for k, v in candidate.items()
                )
            )
            signed_difference = math.sqrt(
                sum(
                    float(np.linalg.norm(signed[k] - v)) ** 2
                    for k, v in candidate_signed.items()
                )
            )
            if max(difference, signed_difference) < 1e-8:
                raise ValueError(
                    f"Boundary indicator fault escaped independent validation: {fault}"
                )
            negative[fault] = {
                "indicator_difference": difference,
                "signed_residual_difference": signed_difference,
            }
        if active_example is None:
            raise ValueError(
                "No marked natural-boundary leaf for refinement qualification"
            )
        old, index, marks = active_example
        for fault, run in (
            (
                "natural_boundary_not_refined",
                lambda: check_refinement(old, old, old, marks),
            ),
            (
                "boundary_not_synchronized",
                lambda: check_boundary(
                    old,
                    np.loadtxt(out / f"adaptive-{index}" / "boundary.dat", ndmin=2)[1:],
                    True,
                ),
            ),
        ):
            try:
                run()
            except ValueError as error:
                negative[fault] = str(error)
            else:
                raise ValueError(f"Fault escaped verifier: {fault}")
        if l_shape:
            segments = np.loadtxt(out / "adaptive-0" / "boundary.dat", ndmin=2)
            where = np.isin(segments[:, 0], [3, 4])
            segments[where, 0] = 7 - segments[where, 0]
            try:
                check_boundary(grid, segments, True)
            except ValueError as exc:
                negative["swapped_notch_tags"] = str(exc)
            else:
                raise ValueError("Swapped notch tags escaped the geometry verifier")
    report = {"levels": levels, "negative_controls": negative}
    write_json(out / "boundary_marking.json", report)
    return report


def l_controls(out, adaptive):
    import copy

    folder = out / "negative_controls"
    folder.mkdir()
    p, q = out / "adaptive-0", out / "adaptive-1"
    old = LeafGrid(p / "cells.dat", True)
    fine = LeafGrid(q / "cells.dat", True)
    segments = np.loadtxt(q / "boundary.dat", ndmin=2)
    marks = np.loadtxt(p / "marks.dat", dtype=int, ndmin=1)
    tests = {}

    def rejected(name, fn):
        try:
            fn()
        except ValueError as error:
            tests[name] = str(error)
        else:
            raise ValueError(f"L fault escaped verification: {name}")

    raw = np.loadtxt(q / "cells.dat", ndmin=2)
    invalid = np.array([[0.5, 0.5, 0, 0.625, 0.5, 0, 0.625, 0.625, 0, 0.5, 0.625, 0]])
    np.savetxt(folder / "occupied_cutout.dat", np.vstack((raw, invalid)))
    rejected("occupied_cutout", lambda: LeafGrid(folder / "occupied_cutout.dat", True))
    close = np.linalg.norm(fine.lo + fine.h[:, None] * 0.5 - 0.5, axis=1).argmin()
    np.savetxt(folder / "crack.dat", np.delete(raw, close, axis=0))
    rejected("corner_crack", lambda: LeafGrid(folder / "crack.dat", True))
    angle = segments.copy()
    ends = angle[:, 1:].copy().reshape(-1, 2)
    ends[np.all(ends == 0.5, axis=1)] = [0.49, 0.51]
    angle[:, 1:] = ends.reshape(-1, 4)
    rejected("changed_reentrant_angle", lambda: check_boundary(fine, angle))
    missing = segments[segments[:, 0] != 3]
    rejected("lost_boundary_attribute", lambda: check_boundary(fine, missing))
    side = segments[segments[:, 0] == 3]
    ordered = side[np.argsort(-side[:, 1])]
    a, b = ordered[:2]
    merge = np.vstack(
        (
            segments[np.any(segments != a, axis=1) & np.any(segments != b, axis=1)],
            [3, *a[1:3], *b[3:5]],
        )
    )
    rejected("unsynchronized_boundary", lambda: check_boundary(fine, merge))
    bad = copy.deepcopy(fine)
    bad.u[next(iter(bad.hanging()))] += 0.125
    essential, _ = check_boundary(fine, segments)
    residual, load, _, _ = quadrature(fine)
    rejected(
        "missing_hanging_constraint",
        lambda: independent_constraints(bad, adaptive[1], residual, load, essential),
    )
    transferred = LeafGrid(q / "transferred.dat", True)
    transferred.field[0, 0] += 0.125
    rejected(
        "incorrect_interpolation",
        lambda: check_refinement(old, fine, transferred, marks),
    )
    _, _, f2, err2 = quadrature(old)
    eta = indicator(old, f2)
    omitted = eta.copy()
    near = np.linalg.norm(old.lo + old.h[:, None] * 0.5 - 0.5, axis=1) < 0.19
    omitted[near] = 0
    if (
        not np.any(near[marks])
        or check_marks(eta, mark(omitted))
        or err2[near].sum() == 0
    ):
        raise ValueError(
            "Omitted corner error did not trigger the L marking qualification"
        )
    np.savetxt(folder / "omitted_corner.dat", omitted)
    tests["indicator_omits_corner"] = (
        "canonical residual marks disagree after removing the corner indicator"
    )
    write_json(folder / "verdicts.json", tests)
    return tests


def run(args, stage):
    out = stage / "archive"
    out.mkdir()
    replay = out / "replay"
    replay.mkdir()
    for name in (
        "run_amr.py",
        "l_mesh.py",
        "amr_solver.cpp.in",
        "CMakeLists.txt",
        "run.py",
        "manufactured.py",
        "boundary_study.py",
        "select_mesh.py",
    ):
        shutil.copyfile(ROOT / name, replay / name)
    spec = {
        "domain": [0, 1, 0, 1],
        "diffusion": 1,
        "exact": "exp(-140*((x-.34)^2+(y-.61)^2))",
        "dirichlet": "exact trace",
        "target_l2": args.target,
        "max_dofs": args.max_dofs,
        "adaptive_levels": args.levels,
        "mark_fraction": 0.5,
        "mark_cap_fraction": 0.25,
    }
    if args.mixed:
        spec.update(
            diffusion="1+.3*x+.2*y",
            exact="exp(-140*((x-.94)^2+(y-.92)^2))",
            boundary=["Dirichlet", "Neumann", "Robin(beta=.8)", "Dirichlet"],
            natural_target_l2=0.35,
        )
    if args.l_shape:
        spec.update(
            exact="exp(-140*((x-.5)^2+(y-.5)^2))",
            geometry="unit square without the upper-right quadrant",
        )
    if args.l_mixed:
        spec.update(
            exact="exp(-140*((x-.46)^2+(y-.46)^2))",
            boundary=["D", "D", "R(beta=.8)", "N", "D", "D"],
        )
    write_json(out / "spec.json", spec)
    programs, mfem_dir, env, versions = toolchain(args.msys2_root)
    write_json(out / "toolchain.json", versions)
    (out / "candidate.cpp").write_text(
        (replay / "amr_solver.cpp.in")
        .read_text(encoding="utf-8-sig")
        .replace("@MIXED@", str(int(args.mixed)))
        .replace("@L_SHAPE@", str(int(args.l_shape))),
        encoding="utf-8",
    )
    binary = (
        build(
            out,
            stage / "build",
            programs,
            mfem_dir,
            env,
            "solver",
            ["-DBOUNDARY_STUDY=ON", f"-DSOURCE_DIR={out.as_posix()}"],
        )
        / "candidate.exe"
    )
    start_mesh = out / "initial.mesh"
    make_mesh(start_mesh, 8, args.l_shape)
    adaptive, uniform = [], []
    old = previous = None
    marks = np.empty(0, dtype=int)
    for step in range(args.levels):
        path = out / f"adaptive-{step}"
        cmd = (
            [binary, start_mesh]
            if old is None
            else [
                binary,
                previous / "used.mesh",
                previous / "sol.gf",
                previous / "marks.dat",
            ]
        )
        grid, eta, row = solve_level(path, cmd, env, args.mixed, args.l_shape)
        if old is not None:
            row["transfer_max_abs"], row["closure_refinements"] = check_refinement(
                old, grid, LeafGrid(path / "transferred.dat", args.l_shape), marks
            )
        marks = mark(eta)
        assert check_marks(eta, marks)
        row["marked_elements"] = len(marks)
        row["captured_indicator_fraction"] = float(eta[marks].sum() / eta.sum())
        centers = grid.lo[marks] + grid.h[marks, None] / 2
        row["mean_marked_center_distance"] = float(
            np.linalg.norm(
                centers
                - (
                    np.array([0.5, 0.5])
                    if args.l_shape
                    else MIXED_CENTER
                    if args.mixed
                    else CENTER
                ),
                axis=1,
            ).mean()
        )
        row["within_dof_budget"] = row["true_dofs"] <= args.max_dofs
        np.savetxt(path / "marks.dat", marks, fmt="%d")
        write_json(path / "verdict.json", row)
        print(
            "adaptive",
            step,
            row["true_dofs"],
            row["true_l2"],
            row["hanging_nodes"],
            flush=True,
        )
        adaptive.append(row)
        if not row["within_dof_budget"]:
            break
        old, previous = grid, path
    boundary_marking = (
        qualify_boundary_marking(out, adaptive, args.controls, args.l_shape)
        if args.mixed
        else None
    )
    for n in (8, 16, 32, 64, 128):
        mesh = out / f"uniform-{n}.mesh"
        make_mesh(mesh, n, args.l_shape)
        path = out / f"uniform-{n}"
        _, _, row = solve_level(path, [binary, mesh], env, args.mixed, args.l_shape)
        row["n"] = n
        write_json(path / "verdict.json", row)
        print("uniform", n, row["true_dofs"], row["true_l2"], flush=True)
        uniform.append(row)
    chosen = qualified_index(adaptive, args.target, args.max_dofs)
    baseline = qualified_index(uniform, args.target, math.inf)
    rejected = (
        controls(out, adaptive, args.target)
        if args.controls and not args.mixed and not args.l_shape and len(adaptive) > 1
        else {}
    )
    if args.controls and args.l_shape and not args.mixed and len(adaptive) > 1:
        rejected = l_controls(out, adaptive)
    result = {
        "status": "qualified" if chosen is not None else "target_unresolved",
        "target_l2": args.target,
        "stop_reason": "dof_budget_exhausted"
        if not adaptive[-1]["within_dof_budget"]
        else "qualification_level_budget",
        "adaptive": adaptive,
        "uniform": uniform,
        "selected_adaptive": chosen,
        "selected_uniform": baseline,
        "negative_controls": boundary_marking["negative_controls"]
        if args.mixed
        else rejected,
        "boundary_marking": boundary_marking,
    }
    if chosen is not None and baseline is not None:
        a, b = adaptive[chosen], uniform[baseline]
        comparable = [row for row in uniform if row["true_dofs"] <= a["true_dofs"]]
        result["comparison"] = {
            "dof_ratio_uniform_to_adaptive": b["true_dofs"] / a["true_dofs"],
            "uniform_error_within_adaptive_dof_budget": min(
                r["true_l2"] for r in comparable
            ),
            "adaptive_end_to_end_s": sum(
                sum(
                    r[k] for k in ("native_wall_s", "verify_wall_s", "indicator_wall_s")
                )
                for r in adaptive[: chosen + 1]
            ),
            "uniform_end_to_end_s": sum(
                sum(
                    r[k] for k in ("native_wall_s", "verify_wall_s", "indicator_wall_s")
                )
                for r in uniform[: baseline + 1]
            ),
        }
    write_json(out / "results.json", result)
    hash_archive(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msys2-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=float, default=0.0015)
    parser.add_argument("--max-dofs", type=int, default=20000)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mixed", action="store_true")
    modes.add_argument("--l-mixed", action="store_true")
    modes.add_argument("--l-shape", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--levels", type=int)
    args = parser.parse_args()
    if args.l_mixed:
        args.l_shape = args.mixed = True
    if args.levels is None:
        args.levels = 13 if args.mixed else 12 if args.l_shape else 10
    if (
        not math.isfinite(args.target)
        or args.target <= 0
        or args.max_dofs < 81
        or args.levels < 2
    ):
        parser.error(
            "Provide a positive target, at least 81 DOFs, and at least two adaptive levels"
        )
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    work = args.msys2_root.resolve().parent / "mfem-ex1-work"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="amr-", dir=work) as temp:
        stage = Path(temp)
        try:
            result = run(args, stage)
        finally:
            shutil.copytree(stage / "archive", args.output, dirs_exist_ok=True)
    return 0 if result["status"] == "qualified" else 2


if __name__ == "__main__":
    raise SystemExit(main())
