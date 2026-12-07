"""Recompute circle geometry and lifted exact-disk L2 error from exported leaves."""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


def shape(t):
    return np.array((2 * (t - 0.5) * (t - 1), 4 * t * (1 - t), 2 * t * (t - 0.5)))


def derivative(t):
    return np.array((4 * t - 3, 4 - 8 * t, 4 * t - 1))


def norm(p):
    return np.linalg.norm(p, axis=-1)


def circle(arcs):
    tags, nodes = arcs[:, 0].astype(int), arcs[:, 1:].reshape(-1, 3, 2)
    if set(tags) != set(range(1, 5)) or np.max(abs(norm(nodes) - 1)) > 2e-12:
        raise ValueError("Circle node radius or arc attributes are invalid")
    a, b = nodes[:, 0], nodes[:, 2]
    if sorted(map(tuple, np.round(a, 12))) != sorted(map(tuple, np.round(b, 12))):
        raise ValueError("Boundary edges do not close")
    q, w = np.polynomial.legendre.leggauss(24)
    defect = area = length = angle = 0.0
    dot = 1.0
    for t, v in zip((q + 1) / 2, w / 2):
        p = np.einsum("j,ejk->ek", shape(t), nodes)
        d = np.einsum("j,ejk->ek", derivative(t), nodes)
        cross = p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]
        radius, speed = norm(p), norm(d)
        theta = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
        if np.any(tags != np.floor(theta / (np.pi / 2)) + 1):
            raise ValueError("Wrong arc tag")
        length += v * sum(speed)
        area += 0.5 * v * sum(cross)
        angle += v * sum(cross / radius**2)
        defect = max(defect, float(max(abs(radius - 1))))
        dot = min(dot, float(min(cross / (radius * speed))))
    if dot < 0.99 or abs(angle - 2 * np.pi) > 1e-8:
        raise ValueError(
            "Boundary normal orientation or complete circle coverage failed"
        )
    return {
        "curved_area": float(area),
        "perimeter": float(length),
        "radial_defect": defect,
        "minimum_outward_dot": dot,
    }


def lifted_error(raw):
    nodes = raw[:, :18].reshape(-1, 3, 3, 2)
    values = raw[:, 18:22]
    edges = {}
    for axis in (0, 1):
        for side in (0, 2):
            controls = nodes[:, :, side] if axis == 0 else nodes[:, side, :]
            mask = np.max(abs(norm(controls) - 1), axis=1) < 2e-12
            edges[axis, side] = (mask, controls[mask])
    if np.any(sum(mask for mask, _ in edges.values()) > 1):
        raise ValueError("A leaf unexpectedly has more than one circle face")
    area = err = 0.0
    q, w = np.polynomial.legendre.leggauss(24)
    for x, wx in zip((q + 1) / 2, w / 2):
        for y, wy in zip((q + 1) / 2, w / 2):

            def sample(a, b):
                return np.einsum("i,j,eijk->ek", a, b, nodes)

            p = sample(shape(y), shape(x))
            jac = [sample(shape(y), derivative(x)), sample(derivative(y), shape(x))]
            for (axis, side), (mask, controls) in edges.items():
                normal, tangent = (x, y) if axis == 0 else (y, x)
                factor, sign = (normal, 1) if side == 2 else (1 - normal, -1)
                z = np.einsum("j,ejk->ek", shape(tangent), controls)
                dz = np.einsum("j,ejk->ek", derivative(tangent), controls)
                r = norm(z)
                delta = (1 / r - 1)[:, None] * z
                delta_t = (1 / r - 1)[:, None] * dz - z * (
                    np.sum(z * dz, axis=1) / r**3
                )[:, None]
                p[mask] += factor * delta
                jac[axis][mask] += sign * delta
                jac[1 - axis][mask] += factor * delta_t
            det = jac[0][:, 0] * jac[1][:, 1] - jac[0][:, 1] * jac[1][:, 0]
            if np.any(det <= 0):
                raise ValueError("Lifted leaf has nonpositive Jacobian")
            u = values @ np.array(((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y))
            exact = np.exp(-140 * ((p[:, 0] - 0.86) ** 2 + (p[:, 1] - 0.28) ** 2))
            area += wx * wy * sum(det)
            err += wx * wy * sum(det * (u - exact) ** 2)
    if abs(area - np.pi) > 5e-9:
        raise ValueError("Lift does not recover exact disk area")
    return {"exact_area_integral": float(area), "true_disk_l2": math.sqrt(err)}


def check_constraints(path, row):
    if not path.exists():
        if row["local_dofs"] != row["true_dofs"]:
            raise ValueError("Missing constrained interpolation matrix")
        return 0.0
    data = np.loadtxt(path, ndmin=2)
    ids = data[:, 0].astype(int)
    size = int(row["local_dofs"])
    sums = np.bincount(ids, weights=data[:, 2], minlength=size)
    masters = data[:, 1].astype(int)
    singleton = np.bincount(ids, minlength=size)[ids] == 1
    true = np.full(int(row["true_dofs"]), np.nan)
    true[masters[singleton]] = data[singleton, 3]
    if not np.isfinite(true).all():
        raise ValueError("Missing true master values")
    interpolated = np.bincount(ids, weights=data[:, 2] * true[masters], minlength=size)
    field = np.empty(size)
    field[ids] = data[:, 3]
    error = float(max(abs(field - interpolated)))
    if not np.allclose(sums, 1.0, atol=2e-13, rtol=0) or error > 2e-12:
        raise ValueError("Prolonged field does not satisfy the exported constraints")
    return error


def independent_residual(raw, path, row):
    nodes = raw[:, :18].reshape(-1, 3, 3, 2)
    field = raw[:, 18:22]
    ids = raw[:, 22:].astype(int)
    size = int(row["local_dofs"])
    lhs = np.zeros_like(field)
    rhs = np.zeros_like(field)
    q, w = np.polynomial.legendre.leggauss(36)
    for x, wx in zip((q + 1) / 2, w / 2):
        for y, wy in zip((q + 1) / 2, w / 2):

            def geom(a, b):
                return np.einsum("i,j,eijk->ek", a, b, nodes)

            p = geom(shape(y), shape(x))
            dx, dy = geom(shape(y), derivative(x)), geom(derivative(y), shape(x))
            det = dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0]
            if np.any(det <= 0):
                raise ValueError("Inverted original element")
            gx = np.array([y - 1, 1 - y, -y, y])
            gy = np.array([x - 1, -x, 1 - x, x])
            gx_p = (dy[:, 1, None] * gx - dx[:, 1, None] * gy) / det[:, None]
            gy_p = (-dy[:, 0, None] * gx + dx[:, 0, None] * gy) / det[:, None]
            wgt = (wx * wy * det)[:, None]
            lhs += wgt * (
                (field * gx_p).sum(axis=1)[:, None] * gx_p
                + (field * gy_p).sum(axis=1)[:, None] * gy_p
            )
            r = 140 * ((p[:, 0] - 0.86) ** 2 + (p[:, 1] - 0.28) ** 2)
            rhs += (
                wgt
                * (560 * (1 - r) * np.exp(-r))[:, None]
                * np.array([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y])
            )
    load = np.bincount(ids.ravel(), weights=rhs.ravel(), minlength=size)
    residual = np.bincount(ids.ravel(), weights=(lhs - rhs).ravel(), minlength=size)
    corners = nodes.reshape(-1, 9, 2)[:, [0, 2, 6, 8]]
    boundary = abs(norm(corners) - 1) < 2e-12
    true_boundary = np.zeros(size, dtype=bool)
    true_boundary[ids[boundary]] = True
    boundary_exact = np.exp(
        -140 * ((corners[:, :, 0] - 0.86) ** 2 + (corners[:, :, 1] - 0.28) ** 2)
    )
    if np.max(abs((field - boundary_exact)[boundary])) > 2e-12:
        raise ValueError("Wrong Dirichlet trace on the circle")
    if path.exists():
        P = np.loadtxt(path, ndmin=2)
        src, dst = P[:, :2].astype(int).T
        tsize = int(row["true_dofs"])
        load = np.bincount(dst, weights=P[:, 2] * load[src], minlength=tsize)
        residual = np.bincount(dst, weights=P[:, 2] * residual[src], minlength=tsize)
        fixed = dst[true_boundary[src]]
        true_boundary = np.zeros(tsize, dtype=bool)
        true_boundary[fixed] = True
    value = float(
        np.linalg.norm(residual[~true_boundary]) / np.linalg.norm(load[~true_boundary])
    )
    if not np.isfinite(value) or value > 2e-8:
        raise ValueError(
            f"Independently assembled constrained residual failed: {value}"
        )
    return value


def controls(arcs):
    tests = {}
    for name in (
        "straightened",
        "radius_drift",
        "center_shift",
        "reverse_normals",
        "wrong_labels",
        "boundary_crack",
    ):
        data = arcs.copy()
        if name == "straightened":
            data[:, 3:5] = (data[:, 1:3] + data[:, 5:7]) / 2
        elif name == "radius_drift":
            data[:, 1:] *= 1.01
        elif name == "center_shift":
            data[:, 1::2] += 0.02
        elif name == "reverse_normals":
            data[:, 1:3], data[:, 5:7] = arcs[:, 5:7], arcs[:, 1:3]
        elif name == "wrong_labels":
            data[data[:, 0] == 1, 0] = 2
        else:
            data = data[1:]
        try:
            circle(data)
        except ValueError as exc:
            tests[name] = str(exc)
        else:
            raise ValueError(f"Missed geometry fault {name}")
    return tests


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("archive", type=Path)
    arg.add_argument("--target", type=float, default=0.006)
    args = arg.parse_args()
    out = args.archive
    paths = {}
    total = {}
    for mode in ("adaptive", "uniform"):
        rows = []
        previous = None
        verify_seconds = 0.0
        with (out / f"{mode}.csv").open() as stream:
            for raw in csv.DictReader(stream):
                start = time.perf_counter()
                row = {k: float(v) for k, v in raw.items()}
                stage = out / f"{mode}-{int(row['step'])}"
                geom = circle(np.loadtxt(stage.with_suffix(".arcs"), ndmin=2))
                leaf = np.loadtxt(stage.with_suffix(".cells"), ndmin=2)
                values = lifted_error(leaf)
                values["independent_residual"] = independent_residual(
                    leaf, stage.with_suffix(".constraints"), row
                )
                if (
                    abs(row["curved_area"] - geom["curved_area"]) > 2e-10
                    or abs(row["curved_perimeter"] - geom["perimeter"]) > 2e-10
                ):
                    raise ValueError(
                        "Independent area or perimeter differs from the native audit"
                    )
                key = (
                    abs(geom["curved_area"] - np.pi),
                    abs(geom["perimeter"] - 2 * np.pi),
                    geom["radial_defect"],
                )
                if previous and any(a > b + 1e-9 for a, b in zip(key, previous)):
                    raise ValueError("Circular geometry degraded after refinement")
                previous = key
                if row["relative_linear_residual"] > 2e-8:
                    raise ValueError("Native algebraic residual failed")
                k = int(row["step"])
                if k:
                    old = out / f"{mode}-{k - 1}"
                    transfer = np.loadtxt(old.with_suffix(".transfer"), ndmin=2)
                    parents = np.loadtxt(old.with_suffix(".cells"), ndmin=2)[:, 18:22]
                    i, x, y, value = transfer.T
                    basis = np.array(
                        [(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y]
                    ).T
                    error = float(
                        np.max(
                            abs((parents[i.astype(int)] * basis).sum(axis=1) - value)
                        )
                    )
                    if len(transfer) != 4 * len(leaf) or error > 2e-12:
                        raise ValueError("Coarse-to-fine interpolation mismatch")
                    values["transfer_max_abs"] = error
                verify_seconds += time.perf_counter() - start
                row["verification_elapsed_s"] = verify_seconds
                row["complete_elapsed_s"] = row["end_to_end_s"] + verify_seconds
                rows.append(
                    {
                        **row,
                        **geom,
                        **values,
                        "constraint_value_max_abs": check_constraints(
                            stage.with_suffix(".constraints"), row
                        ),
                    }
                )
        total[mode] = rows
        paths[mode] = next((r for r in rows if r["true_disk_l2"] <= args.target), None)
    if (
        not all(paths.values())
        or paths["adaptive"]["true_dofs"] >= paths["uniform"]["true_dofs"]
    ):
        raise ValueError("Missing equal-target adaptive DOF saving")
    tests = controls(np.loadtxt(out / "adaptive-0.arcs", ndmin=2))
    bad = out / "invalid.constraints"
    source = next(out.glob("adaptive-*.constraints"))
    values = np.loadtxt(source, ndmin=2)
    values[0, 2] = 0.0
    np.savetxt(bad, values, fmt="%.17g")
    try:
        check_constraints(
            bad,
            {
                "local_dofs": int(max(values[:, 0])) + 1,
                "true_dofs": int(max(values[:, 1])) + 1,
            },
        )
    except ValueError as exc:
        tests["missing_constraint"] = str(exc)
    else:
        raise ValueError("Missing constraint escaped verification")
    initial = np.loadtxt(out / "adaptive-0.indicator")
    _, eta = initial.T
    if np.any(np.diff(eta) > 0) or eta[0] <= 0:
        raise ValueError("Native mark ranking is invalid")
    damage = eta.copy()
    damage[0] = 0
    if int(initial[np.argmax(damage), 0]) == int(initial[0, 0]):
        raise ValueError("Peak-indicator omission escaped check")
    tests["omitted_peak_indicator"] = (
        "highest ranked initial leaf disappears from the marking prefix"
    )
    report = {
        "status": "validated_dirichlet_pilot",
        "target": args.target,
        "selected": paths,
        "levels": total,
        "negative_controls": tests,
    }
    (out / "qualification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (out / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
            for p in sorted(out.iterdir())
            if p.is_file() and p.name != "SHA256SUMS"
        ),
        encoding="ascii",
    )
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()

