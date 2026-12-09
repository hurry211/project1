"""O(N) Smoothed-Aggregation AMG preconditioner in pure NumPy/SciPy.

Built specifically to remove the O(N^1.5) splu bottleneck in sparse_rt1.py so
dual-stream RT1 certification and MFEM-coupled residual smoothing scale cleanly
beyond 1,000,000 DOFs with bounded PCG iteration counts and exact symmetry.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu


def _estimate_spectral_radius(mat: csr_matrix, inv_diag: np.ndarray, steps: int = 8) -> float:
    """Power-iteration estimate of rho(D^{-1} A) with deterministic seed."""
    n = mat.shape[0]
    rng = np.random.default_rng(20261209 + n)
    v = rng.standard_normal(n)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return 2.0
    v /= norm
    rho = 2.0
    for _ in range(steps):
        w = inv_diag * (mat @ v)
        wnorm = float(np.linalg.norm(w))
        if wnorm <= 0.0 or not np.isfinite(wnorm):
            break
        rho = float(v @ w)
        v = w / wnorm
    return max(1.0, abs(rho) * 1.08)


def _pairwise_matching(mat: csr_matrix, theta: float = 0.08, rounds: int = 5) -> np.ndarray:
    """Vectorized Luby heavy-edge pairwise matching returning coarse vertex IDs."""
    n = mat.shape[0]
    diag = np.maximum(mat.diagonal(), 1e-30)
    coo = mat.tocoo()
    mask = coo.row < coo.col
    if not np.any(mask):
        return np.arange(n, dtype=np.int64)

    u = coo.row[mask].astype(np.int64)
    v = coo.col[mask].astype(np.int64)
    a_uv = coo.data[mask]

    # Normalized off-diagonal strength (SPD Laplacian has negative off-diagonals)
    strength = np.abs(a_uv) / np.sqrt(diag[u] * diag[v])
    strong = strength >= theta
    if not np.any(strong):
        strong = strength > 0.0
    u, v, strength = u[strong], v[strong], strength[strong]

    # Prefer strongly coupled pairs, with deterministic hash tie-breaker to prevent conflicts
    tie = ((u * 2654435761 + v * 2246822519) & 0x7FFFFFFF).astype(np.float64) * 1e-13
    edge_score = strength + tie

    matched = np.zeros(n, dtype=bool)
    partner = np.full(n, -1, dtype=np.int64)
    best_score = np.empty(n, dtype=np.float64)

    for _ in range(rounds):
        active = (~matched[u]) & (~matched[v])
        if not np.any(active):
            break
        au = u[active]
        av = v[active]
        as_ = edge_score[active]

        best_score.fill(-1.0)
        np.maximum.at(best_score, au, as_)
        np.maximum.at(best_score, av, as_)

        win = (as_ == best_score[au]) & (as_ == best_score[av])
        if not np.any(win):
            break
        wu = au[win]
        wv = av[win]
        matched[wu] = True
        matched[wv] = True
        partner[wu] = wv
        partner[wv] = wu

    # Assign aggregate indices: pair representatives (i <= partner[i]) + singletons
    rep = np.where(partner >= 0, np.minimum(np.arange(n, dtype=np.int64), partner), np.arange(n, dtype=np.int64))
    _, agg = np.unique(rep, return_inverse=True)
    return agg.astype(np.int64)


def _double_pairwise_aggregate(mat: csr_matrix, theta: float = 0.08) -> tuple[csr_matrix, np.ndarray]:
    """Two passes of heavy-edge matching (~4x coarsening) returning P0 and agg IDs."""
    n = mat.shape[0]
    agg1 = _pairwise_matching(mat, theta=theta)
    n1 = int(agg1.max()) + 1
    p01 = coo_matrix(
        (np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int64), agg1)),
        shape=(n, n1),
    ).tocsr()
    if n1 <= max(64, int(0.8 * n)):
        a1 = (p01.T @ (mat @ p01)).tocsr()
        agg2 = _pairwise_matching(a1, theta=theta)
        agg = agg2[agg1]
    else:
        agg = agg1
    nc = int(agg.max()) + 1
    p0 = coo_matrix(
        (np.ones(n, dtype=np.float64), (np.arange(n, dtype=np.int64), agg)),
        shape=(n, nc),
    ).tocsr()
    return p0, agg


@dataclass(slots=True)
class _AMGLevel:
    matrix: csr_matrix
    inv_diag: np.ndarray
    cheb_c: float
    cheb_d: float
    prolong: csr_matrix | None = None
    restrict: csr_matrix | None = None


class SAAMGPreconditioner:
    """Symmetric Smoothed-Aggregation AMG V-cycle preconditioner for SPD matrices."""

    def __init__(
        self,
        matrix: csr_matrix,
        *,
        max_coarse: int = 1200,
        max_levels: int = 12,
        smooth_omega: float | None = None,
        theta: float = 0.08,
    ):
        t0 = perf_counter()
        self.levels: list[_AMGLevel] = []
        a = matrix.tocsr()
        if a.shape[0] != a.shape[1]:
            raise ValueError("expected square SPD matrix")

        for _ in range(max_levels - 1):
            n = a.shape[0]
            diag = np.maximum(a.diagonal(), 1e-30)
            inv_diag = 1.0 / diag
            rho = _estimate_spectral_radius(a, inv_diag)
            # Symmetric Chebyshev polynomial bounds on [0.22 * rho, rho]
            lam_min = 0.22 * rho
            lam_max = rho
            cheb_d = 0.5 * (lam_max + lam_min)
            cheb_c = 0.5 * (lam_max - lam_min)

            if n <= max_coarse:
                self.levels.append(_AMGLevel(a, inv_diag, cheb_c, cheb_d))
                break

            p0, _ = _double_pairwise_aggregate(a, theta=theta)
            nc = p0.shape[1]
            if nc >= int(0.85 * n):
                self.levels.append(_AMGLevel(a, inv_diag, cheb_c, cheb_d))
                break

            omega = (4.0 / (3.0 * rho)) if smooth_omega is None else float(smooth_omega)
            # Jacobi prolongation smoothing: P = (I - omega D^{-1} A) P0
            ap0 = a @ p0
            dap0 = ap0.multiply(omega * inv_diag[:, None])
            p = (p0 - dap0).tocsr()
            p.eliminate_zeros()
            pt = p.T.tocsr()
            a_coarse = (pt @ (a @ p)).tocsr()
            a_coarse.sum_duplicates()

            self.levels.append(_AMGLevel(a, inv_diag, cheb_c, cheb_d, prolong=p, restrict=pt))
            a = a_coarse
        else:
            diag = np.maximum(a.diagonal(), 1e-30)
            inv_diag = 1.0 / diag
            rho = _estimate_spectral_radius(a, inv_diag)
            self.levels.append(_AMGLevel(a, inv_diag, 0.5 * 0.78 * rho, 0.5 * 1.22 * rho))

        self.coarsest_solve = splu(self.levels[-1].matrix.tocsc())
        self.setup_seconds = perf_counter() - t0
        self.grid_complexity = sum(lvl.matrix.shape[0] for lvl in self.levels) / max(1, matrix.shape[0])
        self.operator_complexity = sum(lvl.matrix.nnz for lvl in self.levels) / max(1, matrix.nnz)

    @staticmethod
    def _cheb_smooth(lvl: _AMGLevel, b: np.ndarray, x: np.ndarray | None, steps: int = 2) -> np.ndarray:
        """Exact Chebyshev polynomial sweep using degree-s Chebyshev nodes."""
        d_c = lvl.cheb_d
        c_c = lvl.cheb_c
        inv_d = lvl.inv_diag
        a = lvl.matrix
        taus = [
            1.0 / (d_c + c_c * float(np.cos((2 * j + 1) * np.pi / (2 * steps))))
            for j in range(steps)
        ]
        if x is None:
            x = taus[0] * (inv_d * b)
            start = 1
        else:
            start = 0
        for tau in taus[start:]:
            r = b - a @ x
            x = x + tau * (inv_d * r)
        return x

    def _v_cycle(self, depth: int, rhs: np.ndarray) -> np.ndarray:
        lvl = self.levels[depth]
        if lvl.prolong is None or depth == len(self.levels) - 1:
            return self.coarsest_solve.solve(rhs)
        x = self._cheb_smooth(lvl, rhs, None, steps=2)
        residual = rhs - lvl.matrix @ x
        coarse_rhs = lvl.restrict @ residual
        coarse_corr = self._v_cycle(depth + 1, coarse_rhs)
        x = x + lvl.prolong @ coarse_corr
        return self._cheb_smooth(lvl, rhs, x, steps=2)

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        return self._v_cycle(0, np.asarray(rhs, dtype=np.float64))
