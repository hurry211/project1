"""Exact rational Prager-Synge and L2 error certificates for mixed Dirichlet/Neumann BCs on (0,1)^2."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial

from .checker import _det, _geometry, _grad, _key, _pairs, _sqrt_upper, edges
from .spec import Mesh, digest_parts, ordered, rational


SIDES = ("bottom", "right", "top", "left")
# Mapping between checker._boundary_side (axis, coord) and named unit-square sides:
# axis=0 -> x=coord (0: left, 1: right); axis=1 -> y=coord (0: bottom, 1: top).
AXIS_SIDE_TO_NAME = {(1, Q(0)): "bottom", (0, Q(1)): "right", (1, Q(1)): "top", (0, Q(0)): "left"}
OUTWARD_NORMAL = {"bottom": (Q(0), Q(-1)), "right": (Q(1), Q(0)),
                  "top": (Q(0), Q(1)), "left": (Q(-1), Q(0))}


def normalize_polynomial_2d(terms):
    """Canonical tuple of (ix, iy, Fraction) with nonzero rational coefficients."""
    acc = defaultdict(Q)
    for item in ordered(terms):
        ix, iy, coef = ordered(item)
        if type(ix) is not int or type(iy) is not int or ix < 0 or iy < 0:
            raise ValueError("polynomial exponents must be nonnegative integers")
        c = rational(coef)
        if c != 0:
            acc[ix, iy] += c
    return tuple((ix, iy, c) for (ix, iy), c in sorted(acc.items()) if c != 0)


def normalize_polynomial_1d(coefs):
    """Canonical tuple of rational coefficients (b_0, b_1, ..., b_d) along side coordinate s in [0, 1]."""
    vals = [rational(v) for v in ordered(coefs)]
    while len(vals) > 1 and vals[-1] == 0:
        vals.pop()
    return tuple(vals) if vals else (Q(0),)


def eval_poly_2d(poly, x, y):
    total = Q()
    for ix, iy, c in poly:
        total += c * (x ** ix) * (y ** iy)
    return total


def add_poly_2d(p, q, scale_q=Q(1)):
    acc = defaultdict(Q)
    for ix, iy, c in p:
        acc[ix, iy] += c
    for ix, iy, c in q:
        acc[ix, iy] += scale_q * c
    return tuple((ix, iy, c) for (ix, iy), c in sorted(acc.items()) if c != 0)


def mul_poly_2d(p, q):
    acc = defaultdict(Q)
    for ix1, iy1, c1 in p:
        for ix2, iy2, c2 in q:
            acc[ix1 + ix2, iy1 + iy2] += c1 * c2
    return tuple((ix, iy, c) for (ix, iy), c in sorted(acc.items()) if c != 0)


@lru_cache(maxsize=16)
def _grundmann_moller_rule(s: int):
    """Exact rational Grundmann-Moller (1978) rule of degree 2*s + 1 on reference triangle.

    Returns tuple of (xi, eta, weight_times_2) where sum(weight_times_2) == 1
    (so multiplying by twice_area / 2 == area integrates over physical triangle K).
    """
    d = 2 * s + 1
    weights = defaultdict(Q)
    for i in range(s + 1):
        denom_coord = d + 2 - 2 * i
        # Factor on reference triangle of area 1/2, multiplied by 2 so total weight is 1:
        factor = ((-1) ** i) * Q(2 * (denom_coord ** d), (4 ** s) * factorial(i) * factorial(d + 2 - i))
        rem = s - i
        for b0 in range(rem + 1):
            for b1 in range(rem - b0 + 1):
                b2 = rem - b0 - b1
                xi = Q(2 * b1 + 1, denom_coord)
                eta = Q(2 * b2 + 1, denom_coord)
                weights[xi, eta] += factor
    return tuple((xi, eta, w) for (xi, eta), w in weights.items() if w != 0)


def integrate_poly_2d_triangle(poly, points):
    """Exact rational integral of P(x, y) over triangle (p0, p1, p2) via Grundmann-Moller rule."""
    if not poly:
        return Q()
    (x0, y0), (x1, y1), (x2, y2) = points
    twice_area = _det(*points)
    dx1, dy1 = x1 - x0, y1 - y0
    dx2, dy2 = x2 - x0, y2 - y0

    total_deg = max(ix + iy for ix, iy, _ in poly)
    rule = _grundmann_moller_rule(total_deg // 2)
    max_x = max(ix for ix, _, _ in poly)
    max_y = max(iy for _, iy, _ in poly)

    acc = Q()
    for xi, eta, w in rule:
        x = x0 + xi * dx1 + eta * dx2
        y = y0 + xi * dy1 + eta * dy2
        xp = [Q(1)]
        for _ in range(max_x):
            xp.append(xp[-1] * x)
        yp = [Q(1)]
        for _ in range(max_y):
            yp.append(yp[-1] * y)
        val = Q()
        for ix, iy, c in poly:
            val += c * xp[ix] * yp[iy]
        acc += w * val
    return (twice_area / 2) * acc


def integrate_poly_1d_interval(coefs, s0, s1):
    """Exact rational integral of sum_k coefs[k] * s^k over [s0, s1] (with s0 <= s1)."""
    total = Q()
    for k, c in enumerate(coefs):
        if c != 0:
            total += c * (s1 ** (k + 1) - s0 ** (k + 1)) / (k + 1)
    return total


def square_poly_1d(coefs):
    out = [Q(0)] * (2 * len(coefs) - 1)
    for i, ci in enumerate(coefs):
        for j, cj in enumerate(coefs):
            out[i + j] += ci * cj
    return tuple(out)


def mixed_constants(boundary_types):
    """Return proven rational (C_F_sq, C_T_sq, m_d) on (0,1)^2 using pi > 3.

    1) Friedrichs constant ||w||^2_{L2(Omega)} <= C_F_sq ||grad w||^2_{L2(Omega)}:
       1D Sturm-Liouville separation gives lambda_x = (m_x / 4) * pi^2 with
       m_x = 4 (both left & right Dirichlet), 1 (one of left/right Dirichlet), 0 (neither),
       and similarly lambda_y = (m_y / 4) * pi^2. Using pi^2 > 9 gives
       lambda_D = ((m_x + m_y) / 4) * pi^2 > 9 * m_d / 4, hence C_F_sq = 4 / (9 * m_d).
       Note: when all 4 sides are Dirichlet, m_d = 8 and C_F_sq = 1/18, identical to cfac/checker.py.

    2) Neumann trace constant ||w||^2_{L2(Gamma_N)} <= C_T_sq ||grad w||^2_{L2(Omega)}:
       - Gamma_N empty: C_T_sq = 0.
       - At most one Neumann side per axis (each Neumann side has an opposite Dirichlet side):
         FTC gives ||w||^2_{L2(S_x)} <= ||d_x w||^2 and ||w||^2_{L2(S_y)} <= ||d_y w||^2, so C_T_sq = 1.
       - Two opposite Neumann sides on one axis and TWO Dirichlet sides on the perpendicular axis (m_perp = 4):
         Weighted identity with (2s-1) and beta=1 gives ||w||^2_{N} <= 3||w||^2 + ||d_s w||^2
         <= (12/36)||d_perp w||^2 + ||d_s w||^2 <= ||grad w||^2, so C_T_sq = 1.
       - Three Neumann sides and ONE Dirichlet side (m_d = 1):
         Opposite Neumann side gives <= ||d_perp w||^2; two parallel Neumann sides with beta=2 give
         <= (5/2)||w||^2 + 2||d_s w||^2 <= (10/9)||d_perp w||^2 + 2||d_s w||^2;
         summing gives (19/9)||d_perp w||^2 + 2||d_s w||^2 <= (19/9)||grad w||^2, so C_T_sq = 19/9.
    """
    if set(boundary_types) != set(SIDES):
        raise ValueError("boundary_types must specify bottom, right, top, left")
    for side, kind in boundary_types.items():
        if kind not in ("dirichlet", "neumann"):
            raise ValueError(f"unsupported boundary condition on {side}: {kind}")
    nx_d = (boundary_types["left"] == "dirichlet") + (boundary_types["right"] == "dirichlet")
    ny_d = (boundary_types["bottom"] == "dirichlet") + (boundary_types["top"] == "dirichlet")
    mx = 4 if nx_d == 2 else (1 if nx_d == 1 else 0)
    my = 4 if ny_d == 2 else (1 if ny_d == 1 else 0)
    m_d = mx + my
    if m_d == 0:
        raise ValueError("at least one Dirichlet side is required for H^1_D coercivity")
    cf_sq = Q(4, 9 * m_d)
    n_neumann = 4 - (nx_d + ny_d)
    if n_neumann == 0:
        ct_sq = Q(0)
    elif n_neumann == 3:
        ct_sq = Q(19, 9)
    else:
        ct_sq = Q(1)
    return cf_sq, ct_sq, m_d


@dataclass(frozen=True, slots=True)
class MixedProblem:
    """Unit-square constant-diffusion mixed Dirichlet/Neumann PDE specification.

    PDE: -div(a grad u) = f in (0,1)^2, u = 0 on Gamma_D, a grad(u) . n = g_N on Gamma_N.
    - loads: cellwise P0 load averages f_h (one per triangle).
    - source_poly: optional exact polynomial f(x, y) as sequence of (ix, iy, coef).
      When provided, each cell load must equal the exact cell average of source_poly.
    - boundary_types: dict mapping bottom/right/top/left -> 'dirichlet' or 'neumann'.
    - neumann_data: dict mapping each Neumann side -> 1D polynomial coefficients (b_0, b_1, ...)
      in the side coordinate s in [0, 1] (x on bottom/top, y on left/right).
    """

    mesh: Mesh
    loads: tuple
    diffusion: Q
    epsilon: Q
    boundary_types: dict
    neumann_data: dict
    source_poly: tuple | None = None

    def __post_init__(self):
        if type(self.mesh) is not Mesh:
            raise ValueError("expected an immutable rational Mesh")
        object.__setattr__(self, "loads", tuple(rational(f) for f in ordered(self.loads)))
        if len(self.loads) != len(self.mesh.triangles):
            raise ValueError("expected one load per triangle")
        for name in ("diffusion", "epsilon"):
            val = rational(getattr(self, name))
            if val <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, val)
        if not isinstance(self.boundary_types, dict) or set(self.boundary_types) != set(SIDES):
            raise ValueError("boundary_types must map bottom, right, top, left")
        btypes = {side: str(self.boundary_types[side]) for side in SIDES}
        mixed_constants(btypes)
        object.__setattr__(self, "boundary_types", btypes)

        if not isinstance(self.neumann_data, dict):
            raise ValueError("neumann_data must be a dict for Neumann sides")
        neumann_sides = {s for s, k in btypes.items() if k == "neumann"}
        if set(self.neumann_data) != neumann_sides:
            raise ValueError("neumann_data keys must match the exact set of Neumann sides")
        ndata = {s: normalize_polynomial_1d(self.neumann_data[s]) for s in SIDES if s in neumann_sides}
        object.__setattr__(self, "neumann_data", ndata)

        if self.source_poly is not None:
            object.__setattr__(self, "source_poly", normalize_polynomial_2d(self.source_poly))

    def digest(self):
        return digest_parts([
            "CFAC/v1/unit-square/mixed-dirichlet-neumann/energy/P1/RT0-right-normal",
            [[str(x), str(y)] for x, y in self.mesh.vertices],
            self.mesh.triangles,
            list(map(str, self.loads)),
            str(self.diffusion),
            str(self.epsilon),
            [[s, self.boundary_types[s]] for s in SIDES],
            [[s, list(map(str, self.neumann_data[s]))] for s in SIDES if s in self.neumann_data],
            None if self.source_poly is None else [[ix, iy, str(c)] for ix, iy, c in self.source_poly],
        ])


@dataclass(frozen=True)
class MixedCertificate:
    status: str
    accepted: bool
    exact_volume_equilibrium: bool
    exact_neumann_equilibrium: bool
    gap_sq: Q | None
    upper_sq: Q | None
    volume_defect_sq: Q | None
    volume_oscillation_sq: Q | None
    neumann_defect_sq: Q | None
    cf_sq: Q | None
    ct_sq: Q | None
    state_digest: str | None
    reason: str


@dataclass(frozen=True)
class MixedL2Certificate:
    status: str
    tolerance: Q
    upper_sq: Q | None
    cf_sq: Q | None
    energy: MixedCertificate


@dataclass(frozen=True)
class MixedQ1L2Certificate:
    status: str
    tolerance: Q
    p1_upper_sq: Q | None
    p1_upper: Q | None
    q1_conversion_sq: Q | None
    q1_conversion_upper: Q | None
    q1_total_upper: Q | None
    q1_total_upper_sq: Q | None
    p1_cert: MixedL2Certificate


def _classify_boundary(mesh, cells, boundary_types):
    """Classify boundary edges by side and collect all Dirichlet vertices (including shared corners)."""
    edge_list = edges(mesh)
    edge_to_cells = defaultdict(list)
    for cid, cell in enumerate(cells):
        for local_idx, eid in enumerate(cell.edge_ids):
            edge_to_cells[eid].append((cid, cell.signs[local_idx]))

    dirichlet_vertices = set()
    boundary_edge_info = {}
    for eid, inc in edge_to_cells.items():
        if len(inc) == 2:
            continue
        cid, sign = inc[0]
        i, j = edge_list[eid]
        p, q = mesh.vertices[i], mesh.vertices[j]
        for axis in (0, 1):
            if p[axis] == q[axis] and p[axis] in (0, 1):
                side = AXIS_SIDE_TO_NAME[axis, p[axis]]
                s0, s1 = sorted((p[1 - axis], q[1 - axis]))
                break
        else:
            raise ValueError("unexpected interior boundary edge")
        boundary_edge_info[eid] = (side, sign, s0, s1, cid)
        if boundary_types[side] == "dirichlet":
            dirichlet_vertices.update((i, j))
    return dirichlet_vertices, boundary_edge_info


def _diam_sq(points):
    p0, p1, p2 = points
    return max(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
        for a, b in ((p0, p1), (p1, p2), (p2, p0))
    )


def check_mixed(problem, trusted_digest, primal, flux, local_oscillation=True):
    """Independently certify ||u - v||_a^2 <= upper_sq for mixed Dirichlet/Neumann BCs on (0,1)^2."""
    try:
        if type(problem) is not MixedProblem or problem.digest() != trusted_digest:
            raise ValueError("frozen mixed problem digest mismatch")
        cells, _, _ = _geometry(problem.mesh)
        dirichlet_vertices, boundary_edges = _classify_boundary(
            problem.mesh, cells, problem.boundary_types
        )
        primal_vals = tuple(rational(x) for x in ordered(primal))
        if len(primal_vals) != len(problem.mesh.vertices):
            raise ValueError("primal vector length mismatch")
        if any(primal_vals[i] != 0 for i in dirichlet_vertices):
            raise ValueError("nonzero primal value on a Dirichlet vertex")

        flux_vals = tuple(rational(x) for x in ordered(flux))
        if len(flux_vals) != len(edges(problem.mesh)):
            raise ValueError("flux vector length mismatch")

        cf_sq, ct_sq, _ = mixed_constants(problem.boundary_types)
        k = problem.diffusion
        gap = vol_defect = vol_osc = local_vol_osc_weighted = Q()
        neumann_defect = neumann_mean_defect = local_neumann_osc_weighted = Q()

        for index, cell in enumerate(cells):
            grads = _grad(cell, primal_vals)
            outward = tuple(sign * flux_vals[e] for sign, e in zip(cell.signs, cell.edge_ids))
            area = cell.twice_area / 2
            mean_load = problem.loads[index]
            div_q = sum(outward) / area
            vol_defect += area * (mean_load + div_q) ** 2

            # 3-midpoint rule integrates quadratic |q - k grad v|^2 exactly on each triangle.
            for i, j in ((1, 2), (2, 0), (0, 1)):
                coords = tuple((cell.points[i][d] + cell.points[j][d]) / 2 for d in (0, 1))
                mismatch_sq = Q()
                for d in (0, 1):
                    qd = sum(F * (coords[d] - pt[d]) for F, pt in zip(outward, cell.points)) / cell.twice_area
                    mismatch_sq += (qd - k * grads[d]) ** 2
                gap += area * mismatch_sq / (3 * k)

            if problem.source_poly is not None:
                exact_integral = integrate_poly_2d_triangle(problem.source_poly, cell.points)
                if exact_integral != area * mean_load:
                    raise ValueError("cell load disagrees with exact polynomial average")
                diff_poly = add_poly_2d(problem.source_poly, ((0, 0, mean_load),), scale_q=Q(-1))
                sq_poly = mul_poly_2d(diff_poly, diff_poly)
                cell_osc = integrate_poly_2d_triangle(sq_poly, cell.points)
                vol_osc += cell_osc
                # Payne-Weinberger on convex triangle K with pi > 3: ||w - bar_w||^2 <= (diam(K)^2 / 9) ||grad w||^2
                local_vol_osc_weighted += (_diam_sq(cell.points) / 9) * cell_osc

        neumann_cell_mult = defaultdict(int)
        for eid, (side, _, _, _, cid) in boundary_edges.items():
            if problem.boundary_types[side] == "neumann":
                neumann_cell_mult[cid] += 1

        for eid, (side, outward_sign, s0, s1, cid) in boundary_edges.items():
            if problem.boundary_types[side] != "neumann":
                continue
            length = s1 - s0
            q_dot_n = (outward_sign * flux_vals[eid]) / length
            g_coefs = list(problem.neumann_data[side])
            diff_1d = [g_coefs[0] - q_dot_n, *g_coefs[1:]]
            edge_total_sq = integrate_poly_1d_interval(square_poly_1d(diff_1d), s0, s1)
            neumann_defect += edge_total_sq

            g_mean = integrate_poly_1d_interval(g_coefs, s0, s1) / length
            edge_mean_sq = length * (g_mean - q_dot_n) ** 2
            edge_osc_sq = edge_total_sq - edge_mean_sq
            neumann_mean_defect += edge_mean_sq

            cell = cells[cid]
            area_k = cell.twice_area / 2
            # Local divergence-trace + Payne-Weinberger bound on zero-mean edge oscillation:
            # ||w - bar_w_K||^2_{L2(e)} <= (4 * |e| * diam(K)^2 / (9 * |K|)) ||grad w||^2_{L2(K)}.
            factor = neumann_cell_mult[cid] * Q(4, 9) * length * _diam_sq(cell.points) / area_k
            local_neumann_osc_weighted += factor * edge_osc_sq

        c_omega_global = cf_sq * (vol_defect + vol_osc) / k
        c_neumann_global = ct_sq * neumann_defect / k
        if not local_oscillation:
            c_omega = c_omega_global
            c_neumann = c_neumann_global
        else:
            v_def_term = cf_sq * vol_defect / k
            v_osc_term = local_vol_osc_weighted / k
            c_omega_local = v_def_term + v_osc_term + (
                2 * _sqrt_upper(v_def_term * v_osc_term) if v_def_term and v_osc_term else Q()
            )
            c_omega = min(c_omega_global, c_omega_local)

            n_def_term = ct_sq * neumann_mean_defect / k
            n_osc_term = local_neumann_osc_weighted / k
            c_neumann_local = n_def_term + n_osc_term + (
                2 * _sqrt_upper(n_def_term * n_osc_term) if n_def_term and n_osc_term else Q()
            )
            c_neumann = min(c_neumann_global, c_neumann_local)

        terms = [gap, c_omega, c_neumann]
        upper = sum(terms)
        for idx_a in range(len(terms)):
            for idx_b in range(idx_a + 1, len(terms)):
                if terms[idx_a] and terms[idx_b]:
                    upper += 2 * _sqrt_upper(terms[idx_a] * terms[idx_b])
        state = digest_parts([trusted_digest, list(map(str, primal_vals)), list(map(str, flux_vals))])
        return MixedCertificate(
            status="CERTIFIED",
            accepted=upper <= problem.epsilon ** 2,
            exact_volume_equilibrium=(vol_defect == 0),
            exact_neumann_equilibrium=(neumann_defect == 0),
            gap_sq=gap,
            upper_sq=upper,
            volume_defect_sq=vol_defect,
            volume_oscillation_sq=vol_osc,
            neumann_defect_sq=neumann_defect,
            cf_sq=cf_sq,
            ct_sq=ct_sq,
            state_digest=state,
            reason="validated mixed-BC original-PDE energy upper bound",
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return MixedCertificate(
            "ESTIMATED", False, False, False, None, None, None, None, None, None, None, None, str(exc)
        )


def _is_right_triangle(points) -> bool:
    for i in range(3):
        p = points[i]
        q = points[(i + 1) % 3]
        r = points[(i + 2) % 3]
        if (q[0] - p[0]) * (r[0] - p[0]) + (q[1] - p[1]) * (r[1] - p[1]) == 0:
            return True
    return False


def _aubin_nitsche_l2_sq(problem, primal_vals, energy):
    """Exact rational O(h^2) Aubin-Nitsche L2^2 upper bound on right-triangle (0,1)^2 mixed-BC meshes."""
    cells, _, _ = _geometry(problem.mesh)
    if not all(_is_right_triangle(c.points) for c in cells):
        return None

    dirichlet_vertices, boundary_edges = _classify_boundary(
        problem.mesh, cells, problem.boundary_types
    )
    nv = len(problem.mesh.vertices)
    k = problem.diffusion
    res = [Q()] * nv
    mass = [Q()] * nv
    h_max_sq = Q()

    for idx, cell in enumerate(cells):
        h_max_sq = max(h_max_sq, _diam_sq(cell.points))
        area = cell.twice_area / 2
        grads = _grad(cell, primal_vals)
        mean_load = problem.loads[idx]

        for local_i, vi in enumerate(cell.tri):
            mass[vi] += area / 3
            if vi in dirichlet_vertices:
                continue
            gx, gy = cell.grads[local_i]
            stiff_term = area * k * (grads[0] * gx + grads[1] * gy)
            if problem.source_poly is not None:
                px, py = cell.points[local_i]
                phi_poly = normalize_polynomial_2d((
                    (0, 0, Q(1) - gx * px - gy * py),
                    (1, 0, gx),
                    (0, 1, gy),
                ))
                load_term = integrate_poly_2d_triangle(mul_poly_2d(problem.source_poly, phi_poly), cell.points)
            else:
                load_term = area * mean_load / 3
            res[vi] += load_term - stiff_term

    edge_list = edges(problem.mesh)
    for eid, (side, _, s0, s1, _) in boundary_edges.items():
        if problem.boundary_types[side] != "neumann":
            continue
        vi, vj = edge_list[eid]
        pi, pj = problem.mesh.vertices[vi], problem.mesh.vertices[vj]
        axis = 0 if side in ("bottom", "top") else 1
        v_lo, v_hi = (vi, vj) if pi[axis] <= pj[axis] else (vj, vi)
        length = s1 - s0
        g_coefs = list(problem.neumann_data[side])
        if v_lo not in dirichlet_vertices:
            phi_lo = [s1 / length, Q(-1) / length]
            prod = [Q()] * (len(g_coefs) + 1)
            for ia, ca in enumerate(g_coefs):
                for ib, cb in enumerate(phi_lo):
                    prod[ia + ib] += ca * cb
            res[v_lo] += integrate_poly_1d_interval(prod, s0, s1)
        if v_hi not in dirichlet_vertices:
            phi_hi = [-s0 / length, Q(1) / length]
            prod = [Q()] * (len(g_coefs) + 1)
            for ia, ca in enumerate(g_coefs):
                for ib, cb in enumerate(phi_hi):
                    prod[ia + ib] += ca * cb
            res[v_hi] += integrate_poly_1d_interval(prod, s0, s1)

    res_norm_sq = sum((res[v] * res[v]) / mass[v] for v in range(nv) if v not in dirichlet_vertices)
    # Liu-Oishi (2013) right-triangle interpolation: ||grad(z - I_h z)|| <= 0.5*h_K ||D^2 z||,
    # ||z - I_h z|| <= 0.25*h_K^2 ||D^2 z||, and ||D^2 z|| = ||Delta z|| on (0,1)^2 mixed D/N.
    a1_sq = (h_max_sq * energy.upper_sq) / (4 * k)
    ih_l2_factor = energy.cf_sq + h_max_sq / 4
    a2_sq = (4 * (ih_l2_factor ** 2) * res_norm_sq) / (k * k)
    return a1_sq + a2_sq + (2 * _sqrt_upper(a1_sq * a2_sq) if a1_sq and a2_sq else Q())


def verify_mixed_l2(problem, trusted_digest, primal, flux, tolerance):
    """Certify an absolute L2 tolerance ||u - v||_{L2(Omega)} <= tolerance under mixed BCs."""
    tol = rational(tolerance)
    if tol <= 0:
        raise ValueError("L2 tolerance must be positive")
    energy = check_mixed(problem, trusted_digest, primal, flux)
    if energy.status != "CERTIFIED":
        return MixedL2Certificate("UNVERIFIED", tol, None, None, energy)
    # Tighter of global Friedrichs (C_F^2/k * U_E^2) and exact O(h^2) Aubin-Nitsche bound:
    friedrichs_l2_sq = (energy.cf_sq * energy.upper_sq) / problem.diffusion
    primal_vals = tuple(rational(x) for x in ordered(primal))
    aubin_sq = _aubin_nitsche_l2_sq(problem, primal_vals, energy)
    upper_l2_sq = friedrichs_l2_sq if aubin_sq is None else min(friedrichs_l2_sq, aubin_sq)
    status = "PASS" if upper_l2_sq <= tol ** 2 else "UNDETERMINED"
    return MixedL2Certificate(status, tol, upper_l2_sq, energy.cf_sq, energy)


def q1_p1_conversion_l2_sq(values, n: int) -> Q:
    """Exact rational ||v_Q1 - v_P1||_{L2((0,1)^2)}^2 for nodal values on an n x n grid.

    On each square [x_i, x_{i+1}] x [y_j, y_{j+1}] of side h = 1/n split along the rising
    diagonal (matching uniform_mesh(n)), v_Q1 - v_P1 = (-a+b+c-d)*(1-s)*t on the lower
    triangle and (-a+b+c-d)*s*(1-t) on the upper triangle, integrating exactly to
    (1 / (90 * n^2)) * (v_sw - v_se - v_nw + v_ne)^2 per cell.
    """
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    vals = tuple(rational(x) for x in ordered(values))
    if len(vals) != (n + 1) ** 2:
        raise ValueError("nodal value vector length mismatch for Q1-P1 conversion")
    total = Q()
    for j in range(n):
        for i in range(n):
            sw = j * (n + 1) + i
            se, nw, ne = sw + 1, sw + n + 1, sw + n + 2
            d = vals[sw] - vals[se] - vals[nw] + vals[ne]
            total += d * d
    return total / (90 * n * n)


def verify_mixed_q1_l2(problem, trusted_digest, primal, flux, tolerance, n: int):
    """Certify ||u - v_Q1||_{L2} <= ||u - v_P1||_{L2} + ||v_Q1 - v_P1||_{L2} <= tolerance."""
    tol = rational(tolerance)
    p1_cert = verify_mixed_l2(problem, trusted_digest, primal, flux, tol)
    if p1_cert.energy.status != "CERTIFIED" or p1_cert.upper_sq is None:
        return MixedQ1L2Certificate("UNVERIFIED", tol, None, None, None, None, None, None, p1_cert)
    conv_sq = q1_p1_conversion_l2_sq(primal, n)
    p1_upper = _sqrt_upper(p1_cert.upper_sq)
    conv_upper = _sqrt_upper(conv_sq)
    total_upper = p1_upper + conv_upper
    total_upper_sq = total_upper * total_upper
    status = "PASS" if total_upper <= tol else "UNDETERMINED"
    return MixedQ1L2Certificate(
        status=status,
        tolerance=tol,
        p1_upper_sq=p1_cert.upper_sq,
        p1_upper=p1_upper,
        q1_conversion_sq=conv_sq,
        q1_conversion_upper=conv_upper,
        q1_total_upper=total_upper,
        q1_total_upper_sq=total_upper_sq,
        p1_cert=p1_cert,
    )
