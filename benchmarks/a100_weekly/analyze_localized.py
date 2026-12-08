"""Validate localized Q8 RHS formulas, forecast crossover from two pilots, and plot transfer curves."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE = REPO_ROOT / "evidence" / "a100-multirhs-20261206"
METHODS = ("jacobi", "lor-amg", "p-mg")
LABELS = ("Jacobi", "LOR-AMG", "p-multigrid")
COLORS = ("#a85817", "#1a7869", "#3b4fa3")
FIELDS = ("round", "position", "method", "rhs", "dofs", "setup_s", "solve_s", "iterations",
          "relative_residual", "cumulative_s", "cumulative_with_residual_s")
COLUMNS = ("round", "horizon", "predicted_method", "actual_method", "correct",
           "regret_s", "forecast_jacobi_s", "forecast_lor_amg_s", "forecast_p_mg_s")


def split(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, data):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


def grouped(data):
    assert len(data) == 108
    by = defaultdict(list)
    for r in data:
        by[int(r["round"]), r["method"]].append(r)
        assert int(r["dofs"]) == 912673 and 0 < float(r["relative_residual"]) <= 3e-10
    assert set(by) == {(r, m) for r in range(1, 4) for m in METHODS}
    for g in by.values():
        assert len(g) == 12 and [int(x["rhs"]) for x in g] == list(range(1, 13))
        assert len({x["setup_s"] for x in g}) == 1
        t = float(g[0]["setup_s"])
        for row in g:
            t += float(row["solve_s"])
            assert abs(t - float(row["cumulative_s"])) < 1e-8
    return by


def analysis(label, by):
    rows = []
    for i in range(1, 4):
        pred, actual, actual_including_residual = [], [], []
        for k in range(3, 13):
            y = {m: float(by[i, m][1]["cumulative_s"]) + (k - 2) * float(by[i, m][1]["solve_s"])
                 for m in METHODS}
            x = {m: float(by[i, m][k - 1]["cumulative_s"]) for m in METHODS}
            x_resid = {m: float(by[i, m][k - 1]["cumulative_with_residual_s"]) for m in METHODS}
            p = min(y, key=y.get)
            a = min(x, key=x.get)
            pred.append(p)
            actual.append(a)
            actual_including_residual.append(min(x_resid, key=x_resid.get))
            rows.append(dict(zip(COLUMNS, [i, k, p, a, int(p == a), x[p] - x[a], *(y[m] for m in METHODS)])))
    return rows


def verify_rhs_formula():
    centers = [(0.5, 0.5, 0.5), (0.22, 0.37, 0.63), (0.75, 0.74, 0.29), (0.13, 0.68, 0.50)]
    widths = [48.0, 96.0, 192.0]
    rng = np.random.default_rng(56)
    q, w = np.polynomial.legendre.leggauss(48)
    r = (q + 1) / 2
    xyz = np.stack(np.meshgrid(r, r, r, indexing="ij"), axis=-1)
    quadrature = (w[:, None, None] * w[None, :, None] * w[None, None, :]) / 8
    distances, finite_diff_errors = [], []
    for i in range(12):
        c = np.array(centers[i % 4])
        a = widths[i % 3]

        def u(x):
            return np.exp(-a * np.sum((x - c) ** 2, axis=-1)) * np.prod(np.sin(np.pi * x), axis=-1)

        def rhs(x):
            s = np.sin(np.pi * x)
            m = x - c
            terms = (4 * a * a * m * m - 2 * a - np.pi * np.pi) * s - 4 * a * m * np.pi * np.cos(np.pi * x)
            return -np.exp(-a * np.sum(m * m, axis=-1)) * sum(
                terms[..., d] * np.prod(np.delete(s, d, axis=-1), axis=-1) for d in range(3)
            )

        x = c + rng.uniform(-0.14, 0.14, size=(30, 3))
        h = 3e-5
        rhs_fd = -sum((u(x + e) - 2 * u(x) + u(x - e)) / h ** 2 for e in np.eye(3) * h)
        err = np.linalg.norm(rhs_fd - rhs(x)) / np.linalg.norm(rhs(x))
        assert err < 2e-6
        finite_diff_errors.append(float(err))
        energy = quadrature * rhs(xyz) ** 2
        distances.append(float(energy[np.linalg.norm(xyz - c, axis=-1) <= 0.2].sum() / energy.sum()))
    return max(finite_diff_errors), min(distances), max(distances)


def plot(old, new, output_png):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.1), layout="constrained")
    xs = np.arange(1, 13)
    for col, (title, by, crossing) in enumerate(
        (("Previous sine-mode RHS", old, 8), ("Localized RHS", new, None))
    ):
        if crossing is None:
            crossing = next(
                (k for k in xs if
                 median(float(by[i, "lor-amg"][k - 1]["cumulative_s"]) for i in range(1, 4)) <
                 median(float(by[i, "p-mg"][k - 1]["cumulative_s"]) for i in range(1, 4))),
                None,
            )
        axes[0, col].set_title(title)
        for row in (0, 1):
            ax = axes[row, col]
            ax.set(xticks=xs)
            ax.grid(axis="y", alpha=0.2)
            for method, label, color in zip(METHODS, LABELS, COLORS):
                if row == 1 and method == "jacobi":
                    continue
                curves = np.array([[float(x["cumulative_s"]) for x in by[i, method]] for i in range(1, 4)])
                ax.fill_between(xs, curves.min(axis=0), curves.max(axis=0), alpha=0.15, color=color, linewidth=0)
                ax.plot(xs, np.median(curves, axis=0), marker="o", markersize=4, color=color, label=label)
            if row == 1:
                if crossing is not None:
                    ax.axvline(crossing, linestyle=":", color="#6b7280", linewidth=1)
                    ax.annotate(f"First LOR-AMG lead: {crossing}", xy=(0.98, 0.07),
                                xycoords="axes fraction", ha="right", fontsize=9)
                ax.set_xlabel("Right-hand sides completed")
    axes[0, 0].set_ylabel("Setup + cumulative PCG (s)")
    axes[1, 0].set_ylabel("Setup + cumulative PCG (s)\nTwo leading methods")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("Q8 Poisson on one A100 - 912,673 DOFs")
    fig.savefig(output_png, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sine", type=Path, default=DEFAULT_EVIDENCE / "q8_multirhs.csv")
    parser.add_argument("--localized", type=Path, default=DEFAULT_EVIDENCE / "localized_q8.csv")
    parser.add_argument("--forecast-out", type=Path)
    parser.add_argument("--plot-out", type=Path)
    args = parser.parse_args()
    max_fd, min_share, max_share = verify_rhs_formula()
    original = grouped(split(args.sine))
    localized = grouped(split(args.localized))
    rows = analysis("Localized RHS", localized)
    correct = sum(r["correct"] for r in rows)
    print(f"max_fd_error={max_fd:.3e} energy_share=[{min_share:.4f}, {max_share:.4f}] correct={correct}/{len(rows)}")
    if args.forecast_out is not None:
        write_csv(args.forecast_out, COLUMNS, rows)
    if args.plot_out is not None:
        plot(original, localized, args.plot_out)


if __name__ == "__main__":
    main()
