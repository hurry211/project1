"""O(N) Aggregation Multigrid preconditioner in pure NumPy/SciPy.

Uses fast CSR-native Luby heavy-edge double-pairwise matching, exact P0^T A P0
Galerkin coarsening via 1D index remapping (eliminating O(N) sparse P^T A P
multiplications and fill-in), symmetric Chebyshev-root polynomial smoothers,
and a linear symmetric W-cycle (Notay AGMG principle) for mesh-independent
O(1) PCG convergence at 1,000,000+ DOFs.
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
    """Vectorized Luby heavy-edge pairwise matching directly from CSR arrays."""
    n = mat.shape[0]
    diag = np.maximum(mat.diagonal(), 1e-30)
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(mat.indptr))
    cols = mat.indices.astype(np.int64, copy=False)
    mask = rows < cols
    if not np.any(mask):
        return np.arange(n, dtype=np.int64)

    u = rows[mask]
    v = cols[mask]
    a_uv = mat.data[mask]

    strength = np.abs(a_uv) / np.sqrt(diag[u] * diag[v])
    strong = strength >= theta
    if not np.any(strong):
        strong = strength > 0.0
    u, v, strength = u[strong], v[strong], strength[strong]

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

    rep = np.where(partner >= 0, np.minimum(np.arange(n, dtype=np.int64), partner), np.arange(n, dtype=np.int64))
    _, agg = np.unique(rep, return_inverse=True)
    return agg.astype(np.int64)


def _coarsen_p0(mat: csr_matrix, agg: np.ndarray, nc: int) -> csr_matrix:
    """Fast Galerkin coarsening A_c = P0^T A P0 via 1D index remapping (no sparse matmul)."""
    n = mat.shape[0]
    rows = np.repeat(agg, np.diff(mat.indptr))
    cols = agg[mat.indices]
    a_c = coo_matrix((mat.data, (rows, cols)), shape=(nc, nc)).tocsr()
    a_c.sum_duplicates()
    return a_c


def _double_pairwise_aggregate(mat: csr_matrix, theta: float = 0.08) -> tuple[np.ndarray, int, csr_matrix]:
    """Two passes of heavy-edge matching (~4x coarsening) returning agg IDs, nc, and A_c."""
    n = mat.shape[0]
    agg1 = _pairwise_matching(mat, theta=theta)
    n1 = int(agg1.max()) + 1
    a1 = _coarsen_p0(mat, agg1, n1)
    if n1 <= max(64, int(0.8 * n)):
        agg2 = _pairwise_matching(a1, theta=theta)
        agg = agg2[agg1]
        nc = int(agg.max()) + 1
        a_c = _coarsen_p0(a1, agg2, nc)
    else:
        agg = agg1
        nc = n1
        a_c = a1
    return agg, nc, a_c


@dataclass(slots=True)
class _AMGLevel:
    matrix: csr_matrix
    inv_diag: np.ndarray
    cheb_c: float
    cheb_d: float
    agg: np.ndarray | None = None
    nc: int = 0


class SAAMGPreconditioner:
    """Symmetric Aggregation Multigrid W-cycle preconditioner for SPD matrices."""

    def __init__(
        self,
        matrix: csr_matrix,
        *,
        max_coarse: int = 1200,
        max_levels: int = 12,
        smooth_omega: float | None = None,
        theta: float = 0.08,
        cycle: str = "w",
    ):
        del smooth_omega  # kept for signature compatibility
        t0 = perf_counter()
        self.cycle = cycle
        self.levels: list[_AMGLevel] = []
        a = matrix.tocsr()
        if a.shape[0] != a.shape[1]:
            raise ValueError("expected square SPD matrix")

        t_spec = 0.0
        t_match = 0.0
        t_gal = 0.0

        for _ in range(max_levels - 1):
            n = a.shape[0]
            diag = np.maximum(a.diagonal(), 1e-30)
            inv_diag = 1.0 / diag
            ts0 = perf_counter()
            rho = _estimate_spectral_radius(a, inv_diag)
            t_spec += perf_counter() - ts0
            lam_min = 0.20 * rho
            lam_max = rho
            cheb_d = 0.5 * (lam_max + lam_min)
            cheb_c = 0.5 * (lam_max - lam_min)

            if n <= max_coarse:
                self.levels.append(_AMGLevel(a, inv_diag, cheb_c, cheb_d))
                break

            tm0 = perf_counter()
            agg1 = _pairwise_matching(a, theta=theta)
            n1 = int(agg1.max()) + 1
            t_match += perf_counter() - tm0

            tg0 = perf_counter()
            a1 = _coarsen_p0(a, agg1, n1)
            t_gal += perf_counter() - tg0

            if n1 <= max(64, int(0.8 * n)):
                tm1 = perf_counter()
                agg2 = _pairwise_matching(a1, theta=theta)
                agg = agg2[agg1]
                nc = int(agg.max()) + 1
                t_match += perf_counter() - tm1
                tg1 = perf_counter()
                a_coarse = _coarsen_p0(a1, agg2, nc)
                t_gal += perf_counter() - tg1
            else:
                agg = agg1
                nc = n1
                a_coarse = a1

            if nc >= int(0.85 * n):
                self.levels.append(_AMGLevel(a, inv_diag, cheb_c, cheb_d))
                break

            self.levels.append(_AMGLevel(a, inv_diag, cheb_c, cheb_d, agg=agg, nc=nc))
            a = a_coarse
        else:
            diag = np.maximum(a.diagonal(), 1e-30)
            inv_diag = 1.0 / diag
            ts0 = perf_counter()
            rho = _estimate_spectral_radius(a, inv_diag)
            t_spec += perf_counter() - ts0
            self.levels.append(_AMGLevel(a, inv_diag, 0.5 * 0.80 * rho, 0.5 * 1.20 * rho))

        tc0 = perf_counter()
        self.coarsest_solve = splu(self.levels[-1].matrix.tocsc())
        t_coarsest = perf_counter() - tc0

        self.setup_seconds = perf_counter() - t0
        self.setup_breakdown = {
            "spectral_est_seconds": round(t_spec, 4),
            "matching_seconds": round(t_match, 4),
            "galerkin_seconds": round(t_gal, 4),
            "coarsest_splu_seconds": round(t_coarsest, 4),
        }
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

    def _cycle(self, depth: int, rhs: np.ndarray) -> np.ndarray:
        lvl = self.levels[depth]
        if lvl.agg is None or depth == len(self.levels) - 1:
            return self.coarsest_solve.solve(rhs)
        x = self._cheb_smooth(lvl, rhs, None, steps=2)
        residual = rhs - lvl.matrix @ x
        coarse_rhs = np.bincount(lvl.agg, weights=residual, minlength=lvl.nc)
        if self.cycle == "w" and depth < len(self.levels) - 2:
            # Linear symmetric W-cycle: 2 recursive coarse updates (B_c approx A_c^-1)
            coarse_x = self._cycle(depth + 1, coarse_rhs)
            coarse_res2 = coarse_rhs - self.levels[depth + 1].matrix @ coarse_x
            coarse_x = coarse_x + self._cycle(depth + 1, coarse_res2)
        else:
            coarse_x = self._cycle(depth + 1, coarse_rhs)
        x = x + coarse_x[lvl.agg]
        return self._cheb_smooth(lvl, rhs, x, steps=2)

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        return self._cycle(0, np.asarray(rhs, dtype=np.float64))
