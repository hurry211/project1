"""Independent vectorized IEEE-754 outward-rounded CFAC checker for large meshes.

Follows PO12 strict separation: imports only problem/data specifications and never
touches solver modules. Every geometric determinant, gradient, flux divergence,
Prager-Synge gap integral, oscillation integral, and Poincare floor bound is
evaluated in directed-rounding-equivalent binary64 interval arithmetic using
``numpy.nextafter`` and pairwise tree summation, so upper/lower bounds remain
mathematically enclosing even at 1,000,000+ DOFs.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from time import perf_counter

import numpy as np

from .checker import Certificate, edges as ordered_edges
from .enrichment import EnrichmentRequest, RTMoments
from .spec import Problem, digest_parts, ordered, rational


_NEG_INF = -math.inf
_POS_INF = math.inf
_DEFAULT_CHUNK = 262_144

# Exact reference-triangle L2 Gram matrix entries for (1, r, s, r^2, r*s, s^2).
_POWERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
_MASS_FRACTIONS = tuple(
    tuple(
        Fraction(
            math.factorial(i + k) * math.factorial(j + l),
            math.factorial(i + j + k + l + 2),
        )
        for k, l in _POWERS
    )
    for i, j in _POWERS
)


@dataclass(frozen=True, slots=True)
class IntervalArray:
    """Elementwise finite IEEE-754 binary64 interval enclosure [lo, hi]."""

    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self):
        if self.lo.shape != self.hi.shape:
            raise ValueError("interval endpoint shapes differ")
        if not (np.all(np.isfinite(self.lo)) and np.all(np.isfinite(self.hi))):
            raise ValueError("non-finite floating value in outward interval")
        if np.any(self.lo > self.hi):
            raise ValueError("inverted interval encountered")


def fraction_to_interval(value) -> tuple[float, float]:
    """Convert an int, float, or Fraction into the tightest binary64 enclosure."""
    if isinstance(value, IntervalArray):
        if value.lo.size != 1:
            raise ValueError("expected scalar interval")
        return float(value.lo.reshape(-1)[0]), float(value.hi.reshape(-1)[0])
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError("expected finite scalar")
        if isinstance(value, float):
            return f, f
        exact = Fraction(value)
    else:
        exact = rational(value)
    approx = float(exact)
    if not math.isfinite(approx):
        raise ValueError("scalar overflows IEEE-754 binary64")
    rep = Fraction(approx)
    if rep == exact:
        return approx, approx
    if rep < exact:
        return approx, math.nextafter(approx, _POS_INF)
    return math.nextafter(approx, _NEG_INF), approx


def exact_iv(values, *, shape=None) -> IntervalArray:
    """Enclose numeric arrays or rational sequences into IEEE-754 intervals."""
    if isinstance(values, IntervalArray):
        return values
    if isinstance(values, np.ndarray) and np.issubdtype(values.dtype, np.number):
        arr = np.asarray(values, dtype=np.float64)
        if shape is not None and arr.shape != shape:
            raise ValueError(f"expected shape {shape}, got {arr.shape}")
        return IntervalArray(arr, arr)
    seq = list(ordered(values))
    lo = np.empty(len(seq), dtype=np.float64)
    hi = np.empty(len(seq), dtype=np.float64)
    for idx, val in enumerate(seq):
        if isinstance(val, Fraction):
            lo[idx], hi[idx] = fraction_to_interval(val)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            f = float(val)
            if isinstance(val, float):
                lo[idx] = hi[idx] = f
            else:
                lo[idx], hi[idx] = fraction_to_interval(val)
        else:
            lo[idx], hi[idx] = fraction_to_interval(val)
    if shape is not None:
        lo = lo.reshape(shape)
        hi = hi.reshape(shape)
    return IntervalArray(lo, hi)


def scalar_iv(value) -> IntervalArray:
    """Scalar 0-d binary64 IntervalArray."""
    lo, hi = fraction_to_interval(value)
    return IntervalArray(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))


def iv_neg(a: IntervalArray) -> IntervalArray:
    return IntervalArray(-a.hi, -a.lo)


def iv_add(a: IntervalArray, b: IntervalArray) -> IntervalArray:
    lo = np.nextafter(a.lo + b.lo, _NEG_INF)
    hi = np.nextafter(a.hi + b.hi, _POS_INF)
    return IntervalArray(lo, hi)


def iv_sub(a: IntervalArray, b: IntervalArray) -> IntervalArray:
    lo = np.nextafter(a.lo - b.hi, _NEG_INF)
    hi = np.nextafter(a.hi - b.lo, _POS_INF)
    return IntervalArray(lo, hi)


def iv_mul(a: IntervalArray, b: IntervalArray) -> IntervalArray:
    p1 = a.lo * b.lo
    p2 = a.lo * b.hi
    p3 = a.hi * b.lo
    p4 = a.hi * b.hi
    lo = np.nextafter(np.minimum(np.minimum(p1, p2), np.minimum(p3, p4)), _NEG_INF)
    hi = np.nextafter(np.maximum(np.maximum(p1, p2), np.maximum(p3, p4)), _POS_INF)
    return IntervalArray(lo, hi)


def iv_scale(a: IntervalArray, c: int | float | Fraction) -> IntervalArray:
    """Fast outward multiplication by a constant scalar."""
    if isinstance(c, (int, float)) and not isinstance(c, bool):
        f = float(c)
        if f == 0.0:
            z = np.zeros_like(a.lo, dtype=np.float64)
            return IntervalArray(z, z)
        if isinstance(c, int) and (c & (c - 1) == 0 or (-c) & (-c - 1) == 0) and abs(f) < 2**52:
            # Exact power-of-two scaling has zero mantissa rounding when normal.
            if f > 0:
                return IntervalArray(a.lo * f, a.hi * f)
            return IntervalArray(a.hi * f, a.lo * f)
    return iv_mul(a, scalar_iv(c))


def iv_sq(a: IntervalArray) -> IntervalArray:
    s_lo = a.lo * a.lo
    s_hi = a.hi * a.hi
    crosses = (a.lo <= 0.0) & (a.hi >= 0.0)
    raw_lo = np.where(crosses, 0.0, np.minimum(s_lo, s_hi))
    raw_hi = np.maximum(s_lo, s_hi)
    lo = np.where(crosses, 0.0, np.maximum(0.0, np.nextafter(raw_lo, _NEG_INF)))
    hi = np.where(raw_hi == 0.0, 0.0, np.nextafter(raw_hi, _POS_INF))
    return IntervalArray(lo, hi)


def iv_div_pos(a: IntervalArray, b: IntervalArray) -> IntervalArray:
    if np.any(b.lo <= 0.0):
        raise ValueError("denominator interval must be strictly positive")
    q1 = a.lo / b.lo
    q2 = a.lo / b.hi
    q3 = a.hi / b.lo
    q4 = a.hi / b.hi
    lo = np.nextafter(np.minimum(np.minimum(q1, q2), np.minimum(q3, q4)), _NEG_INF)
    hi = np.nextafter(np.maximum(np.maximum(q1, q2), np.maximum(q3, q4)), _POS_INF)
    return IntervalArray(lo, hi)


def iv_sqrt_nonneg(a: IntervalArray) -> IntervalArray:
    if np.any(a.hi < 0.0):
        raise ValueError("cannot take sqrt of strictly negative interval")
    safe_lo = np.maximum(0.0, a.lo)
    safe_hi = np.maximum(0.0, a.hi)
    r_lo = np.sqrt(safe_lo)
    r_hi = np.sqrt(safe_hi)
    lo = np.where(safe_lo == 0.0, 0.0, np.maximum(0.0, np.nextafter(r_lo, _NEG_INF)))
    hi = np.where(safe_hi == 0.0, 0.0, np.nextafter(r_hi, _POS_INF))
    return IntervalArray(lo, hi)


def iv_abs(a: IntervalArray) -> IntervalArray:
    crosses = (a.lo <= 0.0) & (a.hi >= 0.0)
    lo = np.where(crosses, 0.0, np.minimum(np.abs(a.lo), np.abs(a.hi)))
    hi = np.maximum(np.abs(a.lo), np.abs(a.hi))
    return IntervalArray(lo, hi)


def iv_sum_pairwise(a: IntervalArray) -> IntervalArray:
    """Treewise binary reduction in IEEE-754 interval arithmetic."""
    lo = np.asarray(a.lo, dtype=np.float64).ravel()
    hi = np.asarray(a.hi, dtype=np.float64).ravel()
    n = lo.size
    if n == 0:
        z = np.asarray(0.0, dtype=np.float64)
        return IntervalArray(z, z)
    while n > 1:
        half = n // 2
        new_lo = np.nextafter(lo[:half] + lo[half : 2 * half], _NEG_INF)
        new_hi = np.nextafter(hi[:half] + hi[half : 2 * half], _POS_INF)
        if n & 1:
            new_lo[-1] = np.nextafter(new_lo[-1] + lo[-1], _NEG_INF)
            new_hi[-1] = np.nextafter(new_hi[-1] + hi[-1], _POS_INF)
        lo, hi = new_lo, new_hi
        n = lo.size
    return IntervalArray(lo[0], hi[0])


def iv_sum_axis1(a: IntervalArray) -> IntervalArray:
    """Sum over axis=1 (small fixed width, e.g., 3 components) in intervals."""
    acc = IntervalArray(a.lo[:, 0], a.hi[:, 0])
    for col in range(1, a.lo.shape[1]):
        acc = iv_add(acc, IntervalArray(a.lo[:, col], a.hi[:, col]))
    return acc


def _square_integral_iv(coeffs: tuple[IntervalArray, ...]) -> IntervalArray:
    """Outward-rounded reference-triangle integral of (sum c_i phi_i)^2."""
    total: IntervalArray | None = None
    for i, ci in enumerate(coeffs):
        mi = scalar_iv(_MASS_FRACTIONS[i][i])
        term = iv_mul(mi, iv_sq(ci))
        total = term if total is None else iv_add(total, term)
        for j in range(i + 1, len(coeffs)):
            mij = _MASS_FRACTIONS[i][j]
            if mij:
                cross = iv_mul(scalar_iv(2 * mij), iv_mul(ci, coeffs[j]))
                total = iv_add(total, cross)
    assert total is not None
    return total


@dataclass(frozen=True, slots=True)
class BatchMesh:
    """Validated unit-square triangular mesh topology and outward-rounded geometry."""

    vertices: IntervalArray  # (NV, 2)
    triangles: np.ndarray  # (M, 3) int64
    edge_pairs: np.ndarray  # (NE, 2) int64
    cell_edge_ids: np.ndarray  # (M, 3) int64
    cell_edge_signs: np.ndarray  # (M, 3) int8
    boundary_vertices: np.ndarray  # (NV,) bool
    boundary_edges: np.ndarray  # (NE,) bool
    free_vertices: np.ndarray  # (NF,) int64
    twice_area: IntervalArray  # (M,)
    grads: IntervalArray  # (M, 3, 2)
    points: IntervalArray  # (M, 3, 2)


@dataclass(frozen=True, slots=True)
class BatchCertificate(Certificate):
    """CFAC certificate augmented with IEEE-754 interval enclosures and timing."""

    gap_interval: tuple[float, float] | None
    upper_interval: tuple[float, float] | None
    defect_interval: tuple[float, float] | None
    oscillation_interval: tuple[float, float] | None
    original_residual_interval: tuple[float, float] | None
    check_seconds: float


@dataclass(frozen=True, slots=True)
class BatchFloorAssessment:
    """Vectorized outward-rounded Poincare floor assessment."""

    certificate: BatchCertificate
    verdict: str
    primal_lower: float
    primal_upper: float
    dual_lower: float
    dual_upper: float
    floor_lower: float
    floor_upper: float


def prepare_mesh_arrays(vertices, triangles) -> BatchMesh:
    """Independently check unit-square topology and cache outward cell geometry."""
    if isinstance(vertices, np.ndarray):
        v_arr = np.asarray(vertices, dtype=np.float64)
        if v_arr.ndim != 2 or v_arr.shape[1] != 2:
            raise ValueError("expected (NV, 2) vertices")
        v_iv = IntervalArray(v_arr, v_arr)
    else:
        v_seq = ordered(vertices)
        if any(len(p) != 2 for p in v_seq):
            raise ValueError("expected two coordinates per vertex")
        flat = [coord for p in v_seq for coord in p]
        v_iv = exact_iv(flat, shape=(len(v_seq), 2))

    nv = v_iv.lo.shape[0]
    if nv < 3:
        raise ValueError("mesh must have at least three vertices")
    if isinstance(triangles, np.ndarray):
        tris = np.asarray(triangles, dtype=np.int64)
    else:
        tris = np.asarray(ordered(triangles), dtype=np.int64)
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError("expected non-empty (M, 3) triangle connectivity")
    if np.any(tris < 0) or np.any(tris >= nv):
        raise ValueError("triangle vertex index out of range")
    if np.any((tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 0] == tris[:, 2])):
        raise ValueError("degenerate repeated vertex in triangle")

    # Box containment on [0, 1]^2 (exact endpoints allowed; outward box check fails only if strictly outside)
    if np.any(v_iv.hi[:, 0] < 0.0) or np.any(v_iv.lo[:, 0] > 1.0) or np.any(v_iv.hi[:, 1] < 0.0) or np.any(v_iv.lo[:, 1] > 1.0):
        raise ValueError("vertex lies outside the unit square")

    p_lo = v_iv.lo[tris]  # (M, 3, 2)
    p_hi = v_iv.hi[tris]
    pts = IntervalArray(p_lo, p_hi)

    p0 = IntervalArray(p_lo[:, 0, :], p_hi[:, 0, :])
    p1 = IntervalArray(p_lo[:, 1, :], p_hi[:, 1, :])
    p2 = IntervalArray(p_lo[:, 2, :], p_hi[:, 2, :])

    dx1 = iv_sub(IntervalArray(p1.lo[:, 0], p1.hi[:, 0]), IntervalArray(p0.lo[:, 0], p0.hi[:, 0]))
    dy1 = iv_sub(IntervalArray(p1.lo[:, 1], p1.hi[:, 1]), IntervalArray(p0.lo[:, 1], p0.hi[:, 1]))
    dx2 = iv_sub(IntervalArray(p2.lo[:, 0], p2.hi[:, 0]), IntervalArray(p0.lo[:, 0], p0.hi[:, 0]))
    dy2 = iv_sub(IntervalArray(p2.lo[:, 1], p2.hi[:, 1]), IntervalArray(p0.lo[:, 1], p0.hi[:, 1]))
    twice_area = iv_sub(iv_mul(dx1, dy2), iv_mul(dy1, dx2))
    if np.any(twice_area.lo <= 0.0):
        raise ValueError("triangle orientation is non-positive or interval crosses zero")

    # Compute P1 nodal basis gradients: g_i = ((y_j - y_k)/det, (x_k - x_j)/det)
    m = tris.shape[0]
    g_lo = np.empty((m, 3, 2), dtype=np.float64)
    g_hi = np.empty((m, 3, 2), dtype=np.float64)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        yj_m_yk = iv_sub(IntervalArray(p_lo[:, j, 1], p_hi[:, j, 1]), IntervalArray(p_lo[:, k, 1], p_hi[:, k, 1]))
        xk_m_xj = iv_sub(IntervalArray(p_lo[:, k, 0], p_hi[:, k, 0]), IntervalArray(p_lo[:, j, 0], p_hi[:, j, 0]))
        gx = iv_div_pos(yj_m_yk, twice_area)
        gy = iv_div_pos(xk_m_xj, twice_area)
        g_lo[:, i, 0], g_hi[:, i, 0] = gx.lo, gx.hi
        g_lo[:, i, 1], g_hi[:, i, 1] = gy.lo, gy.hi
    grads = IntervalArray(g_lo, g_hi)

    # Vectorized edge topology matching sorted(edges(mesh)) lexicographical order.
    a_nodes = tris[:, [1, 2, 0]].ravel()
    b_nodes = tris[:, [2, 0, 1]].ravel()
    u_nodes = np.minimum(a_nodes, b_nodes)
    v_nodes = np.maximum(a_nodes, b_nodes)
    signs = np.where(a_nodes < b_nodes, 1, -1).astype(np.int8)
    edge_keys = u_nodes.astype(np.int64) * np.int64(nv) + v_nodes.astype(np.int64)

    order = np.argsort(edge_keys, kind="mergesort")
    sorted_keys = edge_keys[order]
    sorted_signs = signs[order]

    is_first = np.empty(sorted_keys.size, dtype=bool)
    is_first[0] = True
    is_first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    first_idx = np.flatnonzero(is_first)
    counts = np.diff(np.append(first_idx, sorted_keys.size))
    if np.any((counts != 1) & (counts != 2)):
        raise ValueError("non-manifold edge shared by more than two cells")

    two_mask = counts == 2
    if np.any(two_mask):
        idx2 = first_idx[two_mask]
        if np.any(sorted_signs[idx2] + sorted_signs[idx2 + 1] != 0):
            raise ValueError("inconsistent orientation across shared interior edge")

    ne = first_idx.size
    unique_keys = sorted_keys[first_idx]
    edge_pairs = np.column_stack((unique_keys // np.int64(nv), unique_keys % np.int64(nv)))

    inv = np.cumsum(is_first) - 1
    cell_edge_ids = np.empty(sorted_keys.size, dtype=np.int64)
    cell_edge_ids[order] = inv
    cell_edge_ids = cell_edge_ids.reshape(m, 3)
    cell_edge_signs = signs.reshape(m, 3)

    boundary_edges = counts == 1
    if not np.any(boundary_edges):
        raise ValueError("mesh has no boundary edges")

    b_verts_pair = edge_pairs[boundary_edges]
    bv_lo = v_iv.lo[b_verts_pair]
    bv_hi = v_iv.hi[b_verts_pair]
    on_x0 = (bv_lo[:, :, 0] <= 0.0) & (bv_hi[:, :, 0] >= 0.0)
    on_x1 = (bv_lo[:, :, 0] <= 1.0) & (bv_hi[:, :, 0] >= 1.0)
    on_y0 = (bv_lo[:, :, 1] <= 0.0) & (bv_hi[:, :, 1] >= 0.0)
    on_y1 = (bv_lo[:, :, 1] <= 1.0) & (bv_hi[:, :, 1] >= 1.0)
    seg_on_boundary = (
        (on_x0[:, 0] & on_x0[:, 1])
        | (on_x1[:, 0] & on_x1[:, 1])
        | (on_y0[:, 0] & on_y0[:, 1])
        | (on_y1[:, 0] & on_y1[:, 1])
    )
    if not np.all(seg_on_boundary):
        raise ValueError("boundary edge lies outside unit-square perimeter")

    boundary_vertices = np.zeros(nv, dtype=bool)
    boundary_vertices[b_verts_pair.ravel()] = True
    free_vertices = np.flatnonzero(~boundary_vertices)

    # Reject non-simply-connected hole loops via Euler characteristic for planar triangulation:
    # V - E + F = 1 for simply connected mesh.
    if nv - ne + m != 1:
        raise ValueError("expected a simply connected planar unit-square triangulation")

    return BatchMesh(
        vertices=v_iv,
        triangles=tris,
        edge_pairs=edge_pairs,
        cell_edge_ids=cell_edge_ids,
        cell_edge_signs=cell_edge_signs,
        boundary_vertices=boundary_vertices,
        boundary_edges=boundary_edges,
        free_vertices=free_vertices,
        twice_area=twice_area,
        grads=grads,
        points=pts,
    )


def _check_dirichlet_zero(primal_iv: IntervalArray, boundary_vertices: np.ndarray):
    b_lo = primal_iv.lo[boundary_vertices]
    b_hi = primal_iv.hi[boundary_vertices]
    if np.any(b_lo > 0.0) or np.any(b_hi < 0.0):
        raise ValueError("non-zero Dirichlet boundary value on unit square")


def _cell_loads_interval(
    bm: BatchMesh,
    loads_iv: IntervalArray,
    start: int,
    stop: int,
    original_affine=None,
) -> tuple[IntervalArray, IntervalArray, IntervalArray] | None:
    if original_affine is None:
        return None
    c_iv, a_iv, b_iv = (scalar_iv(v) for v in original_affine)
    pts_lo = bm.points.lo[start:stop]
    pts_hi = bm.points.hi[start:stop]
    f_vals = []
    for corner in range(3):
        xv = IntervalArray(pts_lo[:, corner, 0], pts_hi[:, corner, 0])
        yv = IntervalArray(pts_lo[:, corner, 1], pts_hi[:, corner, 1])
        fv = iv_add(iv_add(c_iv, iv_mul(a_iv, xv)), iv_mul(b_iv, yv))
        f_vals.append(fv)
    mean3_affine = iv_add(iv_add(f_vals[0], f_vals[1]), f_vals[2])
    mean3_p0 = iv_scale(IntervalArray(loads_iv.lo[start:stop], loads_iv.hi[start:stop]), 3)
    if np.any(mean3_affine.hi < mean3_p0.lo) or np.any(mean3_affine.lo > mean3_p0.hi):
        raise ValueError("cell load disagrees with the original affine load projection")
    return f_vals[0], f_vals[1], f_vals[2]


def _compute_rt0_cell_terms(
    bm: BatchMesh,
    primal_iv: IntervalArray,
    flux_iv: IntervalArray,
    loads_iv: IntervalArray,
    k_iv: IntervalArray,
    original_affine=None,
    chunk_size: int = _DEFAULT_CHUNK,
) -> tuple[IntervalArray, IntervalArray, IntervalArray]:
    m = bm.triangles.shape[0]
    gap_chunks_lo, gap_chunks_hi = [], []
    def_chunks_lo, def_chunks_hi = [], []
    osc_chunks_lo, osc_chunks_hi = [], []

    half = scalar_iv(0.5)
    third = scalar_iv(Fraction(1, 3))
    inv_3k = iv_div_pos(scalar_iv(1.0), iv_scale(k_iv, 3))

    for start in range(0, m, chunk_size):
        stop = min(m, start + chunk_size)
        tri = bm.triangles[start:stop]
        g_chunk = IntervalArray(bm.grads.lo[start:stop], bm.grads.hi[start:stop])
        pts_chunk = IntervalArray(bm.points.lo[start:stop], bm.points.hi[start:stop])
        det_chunk = IntervalArray(bm.twice_area.lo[start:stop], bm.twice_area.hi[start:stop])
        area = iv_scale(det_chunk, 0.5)

        # grad(u_h) = sum_i u_i * grad_phi_i
        grad_x = None
        grad_y = None
        for v_idx in range(3):
            u_v = IntervalArray(primal_iv.lo[tri[:, v_idx]], primal_iv.hi[tri[:, v_idx]])
            gx_v = IntervalArray(g_chunk.lo[:, v_idx, 0], g_chunk.hi[:, v_idx, 0])
            gy_v = IntervalArray(g_chunk.lo[:, v_idx, 1], g_chunk.hi[:, v_idx, 1])
            tx = iv_mul(u_v, gx_v)
            ty = iv_mul(u_v, gy_v)
            grad_x = tx if grad_x is None else iv_add(grad_x, tx)
            grad_y = ty if grad_y is None else iv_add(grad_y, ty)
        k_gx = iv_mul(k_iv, grad_x)
        k_gy = iv_mul(k_iv, grad_y)

        # Outward fluxes on local faces 0,1,2
        e_ids = bm.cell_edge_ids[start:stop]
        e_sgn = bm.cell_edge_signs[start:stop].astype(np.float64)
        out_lo = np.where(e_sgn > 0, flux_iv.lo[e_ids], -flux_iv.hi[e_ids])
        out_hi = np.where(e_sgn > 0, flux_iv.hi[e_ids], -flux_iv.lo[e_ids])
        out0 = IntervalArray(out_lo[:, 0], out_hi[:, 0])
        out1 = IntervalArray(out_lo[:, 1], out_hi[:, 1])
        out2 = IntervalArray(out_lo[:, 2], out_hi[:, 2])

        sum_out = iv_add(iv_add(out0, out1), out2)
        div = iv_div_pos(iv_scale(sum_out, 2), det_chunk)
        f_chunk = IntervalArray(loads_iv.lo[start:stop], loads_iv.hi[start:stop])
        def_cell = iv_mul(area, iv_sq(iv_add(f_chunk, div)))

        affine_corners = _cell_loads_interval(bm, loads_iv, start, stop, original_affine)

        gap_cell = None
        osc_cell = None
        for i, j in ((1, 2), (2, 0), (0, 1)):
            for d, k_g in ((0, k_gx), (1, k_gy)):
                pi = IntervalArray(pts_chunk.lo[:, i, d], pts_chunk.hi[:, i, d])
                pj = IntervalArray(pts_chunk.lo[:, j, d], pts_chunk.hi[:, j, d])
                mid_d = iv_mul(half, iv_add(pi, pj))
                q_num = None
                for face_idx, out_f in enumerate((out0, out1, out2)):
                    p_face = IntervalArray(pts_chunk.lo[:, face_idx, d], pts_chunk.hi[:, face_idx, d])
                    term = iv_mul(out_f, iv_sub(mid_d, p_face))
                    q_num = term if q_num is None else iv_add(q_num, term)
                q_d = iv_div_pos(q_num, det_chunk)
                mismatch = iv_sub(q_d, k_g)
                sq_m = iv_sq(mismatch)
                gap_term = iv_mul(iv_mul(area, sq_m), inv_3k)
                gap_cell = gap_term if gap_cell is None else iv_add(gap_cell, gap_term)

            if affine_corners is not None:
                f_mid = iv_mul(half, iv_add(affine_corners[i], affine_corners[j]))
                osc_term = iv_mul(iv_mul(area, iv_sq(iv_sub(f_mid, f_chunk))), third)
                osc_cell = osc_term if osc_cell is None else iv_add(osc_cell, osc_term)

        gap_sum = iv_sum_pairwise(gap_cell)
        def_sum = iv_sum_pairwise(def_cell)
        gap_chunks_lo.append(float(gap_sum.lo))
        gap_chunks_hi.append(float(gap_sum.hi))
        def_chunks_lo.append(float(def_sum.lo))
        def_chunks_hi.append(float(def_sum.hi))
        if osc_cell is not None:
            osc_sum = iv_sum_pairwise(osc_cell)
            osc_chunks_lo.append(float(osc_sum.lo))
            osc_chunks_hi.append(float(osc_sum.hi))
        else:
            osc_chunks_lo.append(0.0)
            osc_chunks_hi.append(0.0)

    gap_iv = iv_sum_pairwise(IntervalArray(np.asarray(gap_chunks_lo), np.asarray(gap_chunks_hi)))
    def_iv = iv_sum_pairwise(IntervalArray(np.asarray(def_chunks_lo), np.asarray(def_chunks_hi)))
    osc_iv = iv_sum_pairwise(IntervalArray(np.asarray(osc_chunks_lo), np.asarray(osc_chunks_hi)))
    return gap_iv, def_iv, osc_iv


def batch_check_rt0(
    problem_or_mesh,
    trusted_digest,
    primal,
    flux,
    *,
    diffusion=None,
    loads=None,
    epsilon=None,
    original_affine=None,
    extra_oscillation_sq=None,
    extra_correction_energy_sq=None,
    digest_inputs: bool = True,
) -> BatchCertificate:
    """Certify original-PDE energy error for P1 primal and RT0 flux via IEEE-754 intervals."""
    t0 = perf_counter()
    try:
        if isinstance(problem_or_mesh, Problem):
            p = problem_or_mesh
            if trusted_digest is not None and p.digest() != trusted_digest:
                raise ValueError("problem digest does not match trusted caller digest")
            bm = prepare_mesh_arrays(p.mesh.vertices, p.mesh.triangles)
            k_val = p.diffusion
            eps_val = p.epsilon
            loads_iv = exact_iv(p.loads, shape=(bm.triangles.shape[0],))
            affine = p.original_affine
        elif isinstance(problem_or_mesh, BatchMesh):
            bm = problem_or_mesh
            if diffusion is None or loads is None or epsilon is None:
                raise ValueError("diffusion, loads, and epsilon are required with BatchMesh")
            k_val = diffusion
            eps_val = epsilon
            loads_iv = exact_iv(loads, shape=(bm.triangles.shape[0],))
            affine = original_affine
        else:
            raise TypeError("expected Problem or BatchMesh")

        nv = bm.vertices.lo.shape[0]
        ne = bm.edge_pairs.shape[0]
        primal_iv = exact_iv(primal, shape=(nv,))
        flux_iv = exact_iv(flux, shape=(ne,))
        _check_dirichlet_zero(primal_iv, bm.boundary_vertices)

        k_iv = scalar_iv(k_val)
        eps_iv = scalar_iv(eps_val)
        if float(k_iv.lo) <= 0.0 or float(eps_iv.lo) <= 0.0:
            raise ValueError("diffusion and epsilon must be positive")

        gap_iv, def_iv, osc_iv = _compute_rt0_cell_terms(bm, primal_iv, flux_iv, loads_iv, k_iv, affine)
        if extra_oscillation_sq is not None:
            osc_iv = iv_add(osc_iv, scalar_iv(extra_oscillation_sq))

        correction_iv = iv_div_pos(iv_add(def_iv, osc_iv), iv_scale(k_iv, 18))
        if extra_correction_energy_sq is not None:
            # Replace global-Poincare bound with sharper cell-Poincare + bias energy bound when provided
            ex_c_iv = scalar_iv(extra_correction_energy_sq)
            def_c_iv = iv_div_pos(def_iv, iv_scale(k_iv, 18))
            cross_dc = iv_scale(iv_sqrt_nonneg(iv_mul(def_c_iv, ex_c_iv)), 2)
            correction_iv = iv_add(iv_add(def_c_iv, ex_c_iv), cross_dc)
        cross_iv = iv_scale(iv_sqrt_nonneg(iv_mul(gap_iv, correction_iv)), 2)
        upper_iv = iv_add(iv_add(gap_iv, correction_iv), cross_iv)
        eps_sq_iv = iv_sq(eps_iv)
        accepted = bool(float(upper_iv.hi) <= float(eps_sq_iv.lo))

        if digest_inputs and isinstance(problem_or_mesh, Problem) and not isinstance(primal, np.ndarray):
            state_digest = digest_parts([
                trusted_digest or "",
                [str(rational(x)) for x in primal],
                [str(rational(q)) for q in flux],
            ])
        else:
            import hashlib
            h = hashlib.sha256()
            h.update((trusted_digest or "batch").encode("utf-8"))
            h.update(np.ascontiguousarray(primal_iv.lo).tobytes())
            h.update(np.ascontiguousarray(flux_iv.lo).tobytes())
            state_digest = h.hexdigest()

        return BatchCertificate(
            status="CERTIFIED",
            accepted=accepted,
            exact_equilibrium=bool(float(def_iv.hi) == 0.0),
            gap_sq=float(gap_iv.hi),
            upper_sq=float(upper_iv.hi),
            state_digest=state_digest,
            defect_sq=float(def_iv.hi),
            oscillation_sq=float(osc_iv.hi),
            reason="validated outward-rounded RT0 original-PDE energy upper bound",
            gap_interval=(max(0.0, float(gap_iv.lo)), float(gap_iv.hi)),
            upper_interval=(max(0.0, float(upper_iv.lo)), float(upper_iv.hi)),
            defect_interval=(max(0.0, float(def_iv.lo)), float(def_iv.hi)),
            oscillation_interval=(max(0.0, float(osc_iv.lo)), float(osc_iv.hi)),
            original_residual_interval=(max(0.0, float(iv_add(def_iv, osc_iv).lo)), float(iv_add(def_iv, osc_iv).hi)),
            check_seconds=perf_counter() - t0,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return BatchCertificate(
            status="ESTIMATED",
            accepted=False,
            exact_equilibrium=False,
            gap_sq=None,
            upper_sq=None,
            state_digest=None,
            defect_sq=None,
            oscillation_sq=None,
            reason=str(exc),
            gap_interval=None,
            upper_interval=None,
            defect_interval=None,
            oscillation_interval=None,
            original_residual_interval=None,
            check_seconds=perf_counter() - t0,
        )


def batch_check_rt1(
    request_or_mesh,
    candidate_or_moments,
    retained_candidate_digest=None,
    *,
    primal=None,
    rt0_flux=None,
    loads=None,
    diffusion=None,
    epsilon=None,
    original_affine=None,
    extra_oscillation_sq=None,
    extra_correction_energy_sq=None,
    parent_batch_mesh: BatchMesh | None = None,
) -> BatchCertificate:
    """Outward-rounded vectorized RT1 independent verifier matching cfac.rt1_checker."""
    t0 = perf_counter()
    try:
        if isinstance(request_or_mesh, EnrichmentRequest) and isinstance(candidate_or_moments, RTMoments):
            req = request_or_mesh
            cand = candidate_or_moments
            if req.order != 1:
                raise ValueError("only RT1 certification is available")
            cand.validate_layout(req)
            if retained_candidate_digest is not None and cand.digest() != retained_candidate_digest:
                raise ValueError("retained RT1 digest mismatch")
            p = req.problem
            bm = parent_batch_mesh if parent_batch_mesh is not None else prepare_mesh_arrays(p.mesh.vertices, p.mesh.triangles)
            primal_iv = exact_iv(req.primal, shape=(bm.vertices.lo.shape[0],))
            _check_dirichlet_zero(primal_iv, bm.boundary_vertices)
            # Parent RT0 consistency check
            parent_cert = batch_check_rt0(p, req.problem_digest, req.primal, req.rt0_flux)
            if parent_cert.status != "CERTIFIED" or parent_cert.state_digest != req.parent_state_digest:
                raise ValueError("stale or invalid parent state")
            face_arr = exact_iv([x for row in cand.face_moments for x in row], shape=(bm.edge_pairs.shape[0], 2))
            cell_arr = exact_iv([x for row in cand.cell_moments for x in row], shape=(bm.triangles.shape[0], 2))
            loads_iv = exact_iv(p.loads, shape=(bm.triangles.shape[0],))
            k_iv = scalar_iv(p.diffusion)
            eps_iv = scalar_iv(p.epsilon)
            affine = p.original_affine
            state_digest = retained_candidate_digest or cand.digest()
        elif isinstance(request_or_mesh, BatchMesh):
            bm = request_or_mesh
            if primal is None or loads is None or diffusion is None or epsilon is None:
                raise ValueError("primal, loads, diffusion, epsilon required for array batch RT1 check")
            if not isinstance(candidate_or_moments, tuple) or len(candidate_or_moments) != 2:
                raise ValueError("expected (face_moments, cell_moments) tuple")
            face_raw, cell_raw = candidate_or_moments
            ne = bm.edge_pairs.shape[0]
            m = bm.triangles.shape[0]
            face_arr = exact_iv(face_raw, shape=(ne, 2))
            cell_arr = exact_iv(cell_raw, shape=(m, 2))
            primal_iv = exact_iv(primal, shape=(bm.vertices.lo.shape[0],))
            _check_dirichlet_zero(primal_iv, bm.boundary_vertices)
            loads_iv = exact_iv(loads, shape=(m,))
            k_iv = scalar_iv(diffusion)
            eps_iv = scalar_iv(epsilon)
            affine = original_affine
            import hashlib
            h = hashlib.sha256()
            h.update(np.ascontiguousarray(face_arr.lo).tobytes())
            h.update(np.ascontiguousarray(cell_arr.lo).tobytes())
            state_digest = retained_candidate_digest or h.hexdigest()
        else:
            raise TypeError("expected (EnrichmentRequest, RTMoments) or (BatchMesh, (faces, cells))")

        m = bm.triangles.shape[0]
        gap_chunks_lo, gap_chunks_hi = [], []
        def_chunks_lo, def_chunks_hi = [], []
        osc_chunks_lo, osc_chunks_hi = [], []
        orig_chunks_lo, orig_chunks_hi = [], []

        one_sixth = scalar_iv(Fraction(1, 6))
        one_half = scalar_iv(0.5)

        for start in range(0, m, _DEFAULT_CHUNK):
            stop = min(m, start + _DEFAULT_CHUNK)
            tri = bm.triangles[start:stop]
            det_c = IntervalArray(bm.twice_area.lo[start:stop], bm.twice_area.hi[start:stop])
            pts_c = IntervalArray(bm.points.lo[start:stop], bm.points.hi[start:stop])
            g_c = IntervalArray(bm.grads.lo[start:stop], bm.grads.hi[start:stop])

            grad_x = None
            grad_y = None
            for v_idx in range(3):
                u_v = IntervalArray(primal_iv.lo[tri[:, v_idx]], primal_iv.hi[tri[:, v_idx]])
                gx_v = IntervalArray(g_c.lo[:, v_idx, 0], g_c.hi[:, v_idx, 0])
                gy_v = IntervalArray(g_c.lo[:, v_idx, 1], g_c.hi[:, v_idx, 1])
                tx = iv_mul(u_v, gx_v)
                ty = iv_mul(u_v, gy_v)
                grad_x = tx if grad_x is None else iv_add(grad_x, tx)
                grad_y = ty if grad_y is None else iv_add(grad_y, ty)
            k_gx = iv_mul(k_iv, grad_x)
            k_gy = iv_mul(k_iv, grad_y)

            xr = iv_sub(IntervalArray(pts_c.lo[:, 1, 0], pts_c.hi[:, 1, 0]), IntervalArray(pts_c.lo[:, 0, 0], pts_c.hi[:, 0, 0]))
            xs = iv_sub(IntervalArray(pts_c.lo[:, 2, 0], pts_c.hi[:, 2, 0]), IntervalArray(pts_c.lo[:, 0, 0], pts_c.hi[:, 0, 0]))
            yr = iv_sub(IntervalArray(pts_c.lo[:, 1, 1], pts_c.hi[:, 1, 1]), IntervalArray(pts_c.lo[:, 0, 1], pts_c.hi[:, 0, 1]))
            ys = iv_sub(IntervalArray(pts_c.lo[:, 2, 1], pts_c.hi[:, 2, 1]), IntervalArray(pts_c.lo[:, 0, 1], pts_c.hi[:, 0, 1]))

            # Face endpoints: diag=0, left=1, bottom=2
            e_ids = bm.cell_edge_ids[start:stop]
            e_sgn = bm.cell_edge_signs[start:stop]
            endpoints = []
            for face_i in range(3):
                mean_iv = IntervalArray(face_arr.lo[e_ids[:, face_i], 0], face_arr.hi[e_ids[:, face_i], 0])
                first_iv = IntervalArray(face_arr.lo[e_ids[:, face_i], 1], face_arr.hi[e_ids[:, face_i], 1])
                s_raw = iv_sub(iv_scale(mean_iv, 4), iv_scale(first_iv, 6))
                e_raw = iv_sub(iv_scale(first_iv, 6), iv_scale(mean_iv, 2))
                pos = (e_sgn[:, face_i] == 1)
                ep_s = IntervalArray(np.where(pos, s_raw.lo, -e_raw.hi), np.where(pos, s_raw.hi, -e_raw.lo))
                ep_e = IntervalArray(np.where(pos, e_raw.lo, -s_raw.hi), np.where(pos, e_raw.hi, -s_raw.lo))
                endpoints.append((ep_s, ep_e))

            (d_s, d_e), (l_s, l_e), (b_s, b_e) = endpoints
            a_c = iv_neg(l_e)
            d_c = iv_neg(b_s)
            c_c = iv_sub(iv_neg(l_s), a_c)
            e_c = iv_sub(iv_neg(b_e), d_c)
            b_plus_h = iv_sub(iv_sub(iv_sub(d_s, a_c), d_c), e_c)
            g_plus_i = iv_sub(iv_sub(iv_sub(d_e, a_c), d_c), c_c)

            mx = IntervalArray(cell_arr.lo[start:stop, 0], cell_arr.hi[start:stop, 0])
            my = IntervalArray(cell_arr.lo[start:stop, 1], cell_arr.hi[start:stop, 1])

            rx = iv_sub(
                iv_sub(iv_div_pos(iv_sub(iv_mul(ys, mx), iv_mul(xs, my)), det_c), iv_mul(one_half, a_c)),
                iv_mul(one_sixth, iv_add(b_plus_h, c_c)),
            )
            ry = iv_sub(
                iv_sub(iv_div_pos(iv_sub(iv_mul(xr, my), iv_mul(yr, mx)), det_c), iv_mul(one_half, d_c)),
                iv_mul(one_sixth, iv_add(e_c, g_plus_i)),
            )
            h_c = iv_scale(iv_add(iv_scale(rx, 2), ry), -8)
            i_c = iv_scale(iv_add(rx, iv_scale(ry, 2)), -8)
            b_c = iv_sub(b_plus_h, h_c)
            g_c2 = iv_sub(g_plus_i, i_c)

            z = IntervalArray(np.zeros(stop - start, dtype=np.float64), np.zeros(stop - start, dtype=np.float64))
            qhat_x = (a_c, b_c, c_c, h_c, i_c, z)
            qhat_y = (d_c, e_c, g_c2, z, h_c, i_c)

            qx = tuple(iv_div_pos(iv_add(iv_mul(xr, u), iv_mul(xs, v)), det_c) for u, v in zip(qhat_x, qhat_y))
            qy = tuple(iv_div_pos(iv_add(iv_mul(yr, u), iv_mul(ys, v)), det_c) for u, v in zip(qhat_x, qhat_y))

            mm_x = (iv_sub(qx[0], k_gx), *qx[1:])
            mm_y = (iv_sub(qy[0], k_gy), *qy[1:])
            sq_gap_ref = iv_add(_square_integral_iv(mm_x), _square_integral_iv(mm_y))
            gap_cell = iv_div_pos(iv_mul(det_c, sq_gap_ref), k_iv)

            div0 = iv_div_pos(iv_add(b_c, g_c2), det_c)
            div1 = iv_div_pos(iv_scale(h_c, 3), det_c)
            div2 = iv_div_pos(iv_scale(i_c, 3), det_c)

            fh = IntervalArray(loads_iv.lo[start:stop], loads_iv.hi[start:stop])
            def_cell = iv_mul(det_c, _square_integral_iv((iv_add(div0, fh), div1, div2)))

            affine_corners = _cell_loads_interval(bm, loads_iv, start, stop, affine)
            if affine_corners is not None:
                f0, f1, f2 = affine_corners
                fr, fs = iv_sub(f1, f0), iv_sub(f2, f0)
                osc_cell = iv_mul(det_c, _square_integral_iv((iv_sub(f0, fh), fr, fs)))
                orig_cell = iv_mul(det_c, _square_integral_iv((iv_add(div0, f0), iv_add(div1, fr), iv_add(div2, fs))))
            else:
                osc_cell = z
                orig_cell = def_cell

            g_s = iv_sum_pairwise(gap_cell)
            d_s = iv_sum_pairwise(def_cell)
            o_s = iv_sum_pairwise(osc_cell)
            or_s = iv_sum_pairwise(orig_cell)
            gap_chunks_lo.append(float(g_s.lo)); gap_chunks_hi.append(float(g_s.hi))
            def_chunks_lo.append(float(d_s.lo)); def_chunks_hi.append(float(d_s.hi))
            osc_chunks_lo.append(float(o_s.lo)); osc_chunks_hi.append(float(o_s.hi))
            orig_chunks_lo.append(float(or_s.lo)); orig_chunks_hi.append(float(or_s.hi))

        gap_iv = iv_sum_pairwise(IntervalArray(np.asarray(gap_chunks_lo), np.asarray(gap_chunks_hi)))
        def_iv = iv_sum_pairwise(IntervalArray(np.asarray(def_chunks_lo), np.asarray(def_chunks_hi)))
        osc_iv = iv_sum_pairwise(IntervalArray(np.asarray(osc_chunks_lo), np.asarray(osc_chunks_hi)))
        orig_iv = iv_sum_pairwise(IntervalArray(np.asarray(orig_chunks_lo), np.asarray(orig_chunks_hi)))

        if extra_oscillation_sq is not None:
            ex_iv = scalar_iv(extra_oscillation_sq)
            osc_iv = iv_add(osc_iv, ex_iv)
            if extra_correction_energy_sq is None:
                # Triangle inequality ||(div q + f_poly) + (f - f_poly)||^2 <= (||a|| + ||b||)^2
                cross_orig = iv_scale(iv_sqrt_nonneg(iv_mul(orig_iv, ex_iv)), 2)
                orig_iv = iv_add(iv_add(orig_iv, ex_iv), cross_orig)

        correction_iv = iv_div_pos(orig_iv, iv_scale(k_iv, 18))
        if extra_correction_energy_sq is not None:
            ex_c_iv = scalar_iv(extra_correction_energy_sq)
            cross_oc = iv_scale(iv_sqrt_nonneg(iv_mul(correction_iv, ex_c_iv)), 2)
            correction_iv = iv_add(iv_add(correction_iv, ex_c_iv), cross_oc)
        cross_iv = iv_scale(iv_sqrt_nonneg(iv_mul(gap_iv, correction_iv)), 2)
        upper_iv = iv_add(iv_add(gap_iv, correction_iv), cross_iv)
        accepted = bool(float(upper_iv.hi) <= float(iv_sq(eps_iv).lo))

        return BatchCertificate(
            status="CERTIFIED",
            accepted=accepted,
            exact_equilibrium=bool(float(def_iv.hi) == 0.0),
            gap_sq=float(gap_iv.hi),
            upper_sq=float(upper_iv.hi),
            state_digest=state_digest,
            defect_sq=float(def_iv.hi),
            oscillation_sq=float(osc_iv.hi),
            reason="validated outward-rounded RT1 original-PDE energy upper bound",
            gap_interval=(max(0.0, float(gap_iv.lo)), float(gap_iv.hi)),
            upper_interval=(max(0.0, float(upper_iv.lo)), float(upper_iv.hi)),
            defect_interval=(max(0.0, float(def_iv.lo)), float(def_iv.hi)),
            oscillation_interval=(max(0.0, float(osc_iv.lo)), float(osc_iv.hi)),
            original_residual_interval=(max(0.0, float(orig_iv.lo)), float(orig_iv.hi)),
            check_seconds=perf_counter() - t0,
        )
    except (ValueError, TypeError, OverflowError) as exc:
        return BatchCertificate(
            status="ESTIMATED",
            accepted=False,
            exact_equilibrium=False,
            gap_sq=None,
            upper_sq=None,
            state_digest=None,
            defect_sq=None,
            oscillation_sq=None,
            reason=str(exc),
            gap_interval=None,
            upper_interval=None,
            defect_interval=None,
            oscillation_interval=None,
            original_residual_interval=None,
            check_seconds=perf_counter() - t0,
        )


def batch_assess_floor(
    bm: BatchMesh,
    primal,
    flux,
    loads,
    diffusion,
    epsilon,
    *,
    primal_trial_free=None,
    dual_trial_reduced=None,
    defect_tol: float = 1e-18,
) -> BatchFloorAssessment:
    """Outward-rounded P1/RT0 floor assessment matching cfac.floor._sparse_bounds.

    Uses lumped-mass Poincare bounds (4/(18*a) Dirichlet, 4*a/9 mean-zero Neumann)
    on assembled P1 stiffness residuals without dense elimination.
    """
    cert = batch_check_rt0(
        bm,
        None,
        primal,
        flux,
        diffusion=diffusion,
        loads=loads,
        epsilon=epsilon,
        digest_inputs=False,
    )
    if cert.status != "CERTIFIED" or cert.defect_sq > defect_tol or cert.oscillation_sq > 0.0:
        return BatchFloorAssessment(
            cert,
            "ACCEPTED" if cert.accepted else "UNDETERMINED",
            0.0,
            cert.gap_sq or 0.0,
            0.0,
            cert.gap_sq or 0.0,
            0.0,
            cert.gap_sq or 0.0,
        )

    nv = bm.vertices.lo.shape[0]
    m = bm.triangles.shape[0]
    k_iv = scalar_iv(diffusion)
    primal_iv = exact_iv(primal, shape=(nv,))
    flux_iv = exact_iv(flux, shape=(bm.edge_pairs.shape[0],))
    loads_iv = exact_iv(loads, shape=(m,))

    # Vectorized assembly of P1 stiffness K_ij, primal RHS, dual RHS, and lumped mass
    mass_lo = np.zeros(nv, dtype=np.float64)
    mass_hi = np.zeros(nv, dtype=np.float64)
    prhs_lo = np.zeros(nv, dtype=np.float64)
    prhs_hi = np.zeros(nv, dtype=np.float64)
    drhs_lo = np.zeros(nv, dtype=np.float64)
    drhs_hi = np.zeros(nv, dtype=np.float64)

    area = iv_scale(bm.twice_area, 0.5)
    third_area = iv_div_pos(area, scalar_iv(3.0))

    # Centroids
    cx = iv_div_pos(
        iv_add(
            IntervalArray(bm.points.lo[:, 0, 0], bm.points.hi[:, 0, 0]),
            iv_add(
                IntervalArray(bm.points.lo[:, 1, 0], bm.points.hi[:, 1, 0]),
                IntervalArray(bm.points.lo[:, 2, 0], bm.points.hi[:, 2, 0]),
            ),
        ),
        scalar_iv(3.0),
    )
    cy = iv_div_pos(
        iv_add(
            IntervalArray(bm.points.lo[:, 0, 1], bm.points.hi[:, 0, 1]),
            iv_add(
                IntervalArray(bm.points.lo[:, 1, 1], bm.points.hi[:, 1, 1]),
                IntervalArray(bm.points.lo[:, 2, 1], bm.points.hi[:, 2, 1]),
            ),
        ),
        scalar_iv(3.0),
    )

    e_sgn = bm.cell_edge_signs.astype(np.float64)
    out_lo = np.where(e_sgn > 0, flux_iv.lo[bm.cell_edge_ids], -flux_iv.hi[bm.cell_edge_ids])
    out_hi = np.where(e_sgn > 0, flux_iv.hi[bm.cell_edge_ids], -flux_iv.lo[bm.cell_edge_ids])

    qx = IntervalArray(np.zeros(m), np.zeros(m))
    qy = IntervalArray(np.zeros(m), np.zeros(m))
    for i in range(3):
        out_i = IntervalArray(out_lo[:, i], out_hi[:, i])
        px = IntervalArray(bm.points.lo[:, i, 0], bm.points.hi[:, i, 0])
        py = IntervalArray(bm.points.lo[:, i, 1], bm.points.hi[:, i, 1])
        qx = iv_add(qx, iv_div_pos(iv_mul(out_i, iv_sub(cx, px)), bm.twice_area))
        qy = iv_add(qy, iv_div_pos(iv_mul(out_i, iv_sub(cy, py)), bm.twice_area))

    # Assemble gradient-dot products for stiffness action on primal and dual trials
    grad_x = IntervalArray(np.zeros(m), np.zeros(m))
    grad_y = IntervalArray(np.zeros(m), np.zeros(m))
    for v_idx in range(3):
        u_v = IntervalArray(primal_iv.lo[bm.triangles[:, v_idx]], primal_iv.hi[bm.triangles[:, v_idx]])
        gx_v = IntervalArray(bm.grads.lo[:, v_idx, 0], bm.grads.hi[:, v_idx, 0])
        gy_v = IntervalArray(bm.grads.lo[:, v_idx, 1], bm.grads.hi[:, v_idx, 1])
        grad_x = iv_add(grad_x, iv_mul(u_v, gx_v))
        grad_y = iv_add(grad_y, iv_mul(u_v, gy_v))
    ak_gx = iv_mul(k_iv, grad_x)
    ak_gy = iv_mul(k_iv, grad_y)

    # Full-vector vertex accumulation with np.add.at + 1-ULP per degree widening safety
    # Account for floating scatter order via local cell-degree multiplicity bound
    load_cell = iv_mul(loads_iv, third_area)
    for v_idx in range(3):
        nodes = bm.triangles[:, v_idx]
        gx_v = IntervalArray(bm.grads.lo[:, v_idx, 0], bm.grads.hi[:, v_idx, 0])
        gy_v = IntervalArray(bm.grads.lo[:, v_idx, 1], bm.grads.hi[:, v_idx, 1])

        stiff_u = iv_mul(area, iv_add(iv_mul(ak_gx, gx_v), iv_mul(ak_gy, gy_v)))
        pr_cell = iv_sub(load_cell, stiff_u)
        dr_cell = iv_neg(iv_div_pos(iv_mul(area, iv_sub(iv_mul(qx, gy_v), iv_mul(qy, gx_v))), k_iv))

        np.add.at(mass_lo, nodes, third_area.lo)
        np.add.at(mass_hi, nodes, third_area.hi)
        np.add.at(prhs_lo, nodes, pr_cell.lo)
        np.add.at(prhs_hi, nodes, pr_cell.hi)
        np.add.at(drhs_lo, nodes, dr_cell.lo)
        np.add.at(drhs_hi, nodes, dr_cell.hi)

    # Account for <= 12 unordered float additions per vertex in np.add.at
    deg_widen = 16.0 * np.finfo(np.float64).eps
    p_abs = np.maximum(np.abs(prhs_lo), np.abs(prhs_hi)) * deg_widen + 1e-300
    d_abs = np.maximum(np.abs(drhs_lo), np.abs(drhs_hi)) * deg_widen + 1e-300
    m_abs = np.maximum(np.abs(mass_lo), np.abs(mass_hi)) * deg_widen
    masses_iv = IntervalArray(np.maximum(0.0, mass_lo - m_abs), mass_hi + m_abs)
    p_res_full = IntervalArray(prhs_lo - p_abs, prhs_hi + p_abs)
    d_res_full = IntervalArray(drhs_lo - d_abs, drhs_hi + d_abs)

    def _stiff_eval(vec_full_iv: IntervalArray, weight_iv: IntervalArray) -> tuple[IntervalArray, IntervalArray]:
        gx_t = IntervalArray(np.zeros(m), np.zeros(m))
        gy_t = IntervalArray(np.zeros(m), np.zeros(m))
        for v_idx in range(3):
            w_v = IntervalArray(vec_full_iv.lo[bm.triangles[:, v_idx]], vec_full_iv.hi[bm.triangles[:, v_idx]])
            gx_v = IntervalArray(bm.grads.lo[:, v_idx, 0], bm.grads.hi[:, v_idx, 0])
            gy_v = IntervalArray(bm.grads.lo[:, v_idx, 1], bm.grads.hi[:, v_idx, 1])
            gx_t = iv_add(gx_t, iv_mul(w_v, gx_v))
            gy_t = iv_add(gy_t, iv_mul(w_v, gy_v))
        energy_cells = iv_mul(iv_mul(area, weight_iv), iv_add(iv_sq(gx_t), iv_sq(gy_t)))
        matvec_lo = np.zeros(nv, dtype=np.float64)
        matvec_hi = np.zeros(nv, dtype=np.float64)
        wgx = iv_mul(weight_iv, gx_t)
        wgy = iv_mul(weight_iv, gy_t)
        for v_idx in range(3):
            nodes = bm.triangles[:, v_idx]
            gx_v = IntervalArray(bm.grads.lo[:, v_idx, 0], bm.grads.hi[:, v_idx, 0])
            gy_v = IntervalArray(bm.grads.lo[:, v_idx, 1], bm.grads.hi[:, v_idx, 1])
            kv = iv_mul(area, iv_add(iv_mul(wgx, gx_v), iv_mul(wgy, gy_v)))
            np.add.at(matvec_lo, nodes, kv.lo)
            np.add.at(matvec_hi, nodes, kv.hi)
        mv_abs = np.maximum(np.abs(matvec_lo), np.abs(matvec_hi)) * deg_widen + 1e-300
        return iv_sum_pairwise(energy_cells), IntervalArray(matvec_lo - mv_abs, matvec_hi + mv_abs)

    # Evaluate primal bounds
    free = bm.free_vertices
    gap_lo, gap_hi = cert.gap_interval
    gap_iv = IntervalArray(np.asarray(gap_lo), np.asarray(gap_hi))
    eps_sq_iv = iv_sq(scalar_iv(epsilon))

    def _space_bounds(res_iv, full_trial, active_mask, weight_iv, poincare_den: float):
        if full_trial is None:
            corr = iv_div_pos(
                iv_sum_pairwise(
                    iv_div_pos(
                        iv_sq(IntervalArray(res_iv.lo[active_mask], res_iv.hi[active_mask])),
                        IntervalArray(masses_iv.lo[active_mask], masses_iv.hi[active_mask]),
                    )
                ),
                iv_scale(weight_iv, poincare_den / 4.0),
            )
            return 0.0, min(gap_hi, float(corr.hi))

        tr_iv = exact_iv(full_trial, shape=(nv,))
        en_iv, kw_iv = _stiff_eval(tr_iv, weight_iv)
        dot_rw = iv_sum_pairwise(
            iv_mul(
                IntervalArray(res_iv.lo[active_mask], res_iv.hi[active_mask]),
                IntervalArray(tr_iv.lo[active_mask], tr_iv.hi[active_mask]),
            )
        )
        gain_iv = iv_sub(iv_scale(dot_rw, 2), en_iv)
        rem_iv = iv_sub(
            IntervalArray(res_iv.lo[active_mask], res_iv.hi[active_mask]),
            IntervalArray(kw_iv.lo[active_mask], kw_iv.hi[active_mask]),
        )
        # Dual quotient space: restore vertex 0 so remainder is on all vertices
        if poincare_den == 9.0:
            rem_0 = iv_neg(iv_sum_pairwise(rem_iv))
            rem_all_lo = np.empty(nv, dtype=np.float64)
            rem_all_hi = np.empty(nv, dtype=np.float64)
            rem_all_lo[0], rem_all_hi[0] = float(rem_0.lo), float(rem_0.hi)
            rem_all_lo[1:], rem_all_hi[1:] = rem_iv.lo, rem_iv.hi
            rem_use = IntervalArray(rem_all_lo, rem_all_hi)
            mass_use = masses_iv
        else:
            rem_use = rem_iv
            mass_use = IntervalArray(masses_iv.lo[active_mask], masses_iv.hi[active_mask])
        corr_iv = iv_div_pos(
            iv_scale(iv_sum_pairwise(iv_div_pos(iv_sq(rem_use), mass_use)), 4),
            iv_scale(weight_iv, int(poincare_den)),
        )
        upper_iv = iv_add(gain_iv, corr_iv)
        return max(0.0, float(gain_iv.lo)), min(gap_hi, float(upper_iv.hi))

    p_full_trial = None
    if primal_trial_free is not None:
        p_full = np.zeros(nv, dtype=np.float64)
        arr = np.asarray(primal_trial_free, dtype=np.float64)
        p_full[free] = arr if arr.size == free.size else arr[free]
        p_full_trial = p_full

    d_full_trial = None
    if dual_trial_reduced is not None:
        d_full = np.zeros(nv, dtype=np.float64)
        arr = np.asarray(dual_trial_reduced, dtype=np.float64)
        d_full[1:] = arr if arr.size == nv - 1 else arr[1:]
        d_full_trial = d_full

    non_zero_mask = np.ones(nv, dtype=bool)
    non_zero_mask[0] = False
    p_lo, p_hi = _space_bounds(p_res_full, p_full_trial, ~bm.boundary_vertices, k_iv, 18.0)
    d_lo, d_hi = _space_bounds(d_res_full, d_full_trial, non_zero_mask, iv_div_pos(scalar_iv(1.0), k_iv), 9.0)

    floor_lo = max(0.0, math.nextafter(gap_lo - p_hi - d_hi, _NEG_INF))
    floor_hi = max(floor_lo, math.nextafter(gap_hi - p_lo - d_lo, _POS_INF))

    eps_sq_lo = float(eps_sq_iv.lo)
    eps_sq_hi = float(eps_sq_iv.hi)
    if cert.accepted:
        verdict = "ACCEPTED"
    elif floor_lo > eps_sq_hi:
        verdict = "PAIR_FUTILE"
    elif floor_hi <= eps_sq_lo:
        verdict = "PAIR_SUFFICIENT"
    else:
        verdict = "UNDETERMINED"

    return BatchFloorAssessment(
        certificate=cert,
        verdict=verdict,
        primal_lower=p_lo,
        primal_upper=p_hi,
        dual_lower=d_lo,
        dual_upper=d_hi,
        floor_lower=floor_lo,
        floor_upper=floor_hi,
    )
