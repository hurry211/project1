"""Replay six Q8 pairs from captured logs and compute both crossover definitions."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from .analyze_localized import COLORS, FIELDS, LABELS, write_csv
from .replay_selection_cost import METHODS, build_report, load

COHORTS = ("sine", "localized")
ORDER = ("sine", "localized", "localized", "sine", "sine", "localized")
COSTS = ("cumulative_s", "cumulative_with_residual_s")


def capture_tables(root):
    cohorts = {label: [] for label in COHORTS}
    preparation = []
    for pair, first in enumerate(ORDER, 1):
        second = "localized" if first == "sine" else "sine"
        for order, label in enumerate((first, second), 1):
            path = root / "raw" / f"{pair:02d}-{order}-{label}.log"
            lines = path.read_text(encoding="utf-8").splitlines()
            prep = [line.split(",")[1:] for line in lines if line.startswith("preparation,")]
            if len(prep) != 1 or len(prep[0]) != 3:
                raise ValueError(f"Expected one preparation record in {path}")
            preparation.append(dict(zip(
                ("pair", "order", "load", "mesh_s", "assembly_and_first_rhs_s", "extra_rhs_s"),
                [pair, order, label, *prep[0]],
            )))
            for line in lines:
                if line.startswith("multirhs,"):
                    fields = line.split(",")[1:]
                    if len(fields) != len(FIELDS) or fields[0] != "1":
                        raise ValueError(f"Malformed driver record in {path}: {line}")
                    fields[0] = pair
                    cohorts[label].append(dict(zip(FIELDS, fields)))
    for label, rows in cohorts.items():
        write_csv(root / f"{label}_paired.csv", FIELDS, rows)
    write_csv(root / "preparation.csv", tuple(preparation[0]), preparation)
    return preparation


def group_csv(path):
    validated = load(path)
    if set(validated) != set(range(1, 7)):
        raise ValueError(f"Expected pairs 1 through 6 in {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    by = {(int(row["round"]), row["method"], int(row["rhs"])): row for row in rows}
    for pair in validated:
        for method in METHODS:
            setup = float(by[pair, method, 1]["setup_s"])
            cumulative, previous_wall = setup, setup
            for rhs in range(1, 13):
                row = by[pair, method, rhs]
                solve = float(row["solve_s"])
                cumulative += solve
                wall = float(row[COSTS[1]])
                if (not math.isfinite(setup) or setup < 0 or not math.isfinite(solve) or solve <= 0
                        or float(row["setup_s"]) != setup or wall < previous_wall
                        or wall < cumulative or not math.isclose(cumulative, float(row[COSTS[0]]),
                                                                 rel_tol=1e-10, abs_tol=1e-10)):
                    raise ValueError(f"Inconsistent Q8 timing in {path}: {row}")
                previous_wall = wall
    return by


def crossings(cohorts):
    rows = []
    for label, data in cohorts.items():
        for pair in range(1, 7):
            row = {"load": label, "pair": pair}
            for cost in COSTS:
                row[cost] = next(
                    (k for k in range(1, 13)
                     if float(data[pair, "lor-amg", k][cost]) < float(data[pair, "p-mg", k][cost])),
                    None,
                )
            rows.append(row)
    return rows


def plot(cohorts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = range(1, 13)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True)
    for col, (label, data) in enumerate(cohorts.items()):
        axes[0, col].set_title(label.capitalize())
        for row, cost in enumerate(COSTS):
            ax = axes[row, col]
            for method, title, color in zip(METHODS, LABELS, COLORS):
                samples = [[float(data[i, method, k][cost]) for i in range(1, 7)] for k in xs]
                ax.fill_between(xs, [min(s) for s in samples], [max(s) for s in samples],
                                color=color, alpha=0.15)
                ax.plot(xs, [median(s) for s in samples], marker=".", color=color, label=title)
            ax.grid(axis="y", alpha=0.25)
            ax.set_xticks(list(xs))
    axes[0, 0].set_ylabel("Setup + cumulative PCG (s)")
    axes[1, 0].set_ylabel("Including residual checks (s)")
    for ax in axes[1]:
        ax.set_xlabel("Right-hand sides completed")
    axes[0, 0].legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze(root, peer_samples=None):
    prep = capture_tables(root)
    cohorts = {label: group_csv(root / f"{label}_paired.csv") for label in COHORTS}
    pairs = crossings(cohorts)
    write_csv(root / "crossover_by_pair.csv", tuple(pairs[0]), pairs)
    replay = build_report(*(root / f"{label}_paired.csv" for label in COHORTS))
    (root / "selection_paired.json").write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")
    plot(cohorts, root / "q8_paired.png")
    summary = {"pairs": 6, "status": "DONE", "other_process_sm_positive_samples": peer_samples,
               "max_residual": max(float(r["relative_residual"]) for data in cohorts.values() for r in data.values())}
    report = ["# E1 — Q8 paired experiment", "",
              "Compare sine and localized loads on the same A100. Six pairs in the prescribed ABBA order.",
              "12³ hexahedra, Q8, 912,673 DOFs, FP64, one rank, zero initial iterates, original PCG.",
              "Each raw log records the exact invocation and the idle gate. GPU process samples are in gpu-A.log.",
              "", "## First RHS where LOR-AMG leads p-MG", "",
              "| Load | Pair | Setup + PCG | Including residual checks |",
              "| --- | --- | ---: | ---: |"]
    for record in pairs:
        report.append("| {load} | {pair} | {cumulative_s} | {cumulative_with_residual_s} |".format(**record))
    for label in COHORTS:
        values = [[r[cost] for r in pairs if r["load"] == label] for cost in COSTS]
        summary[f"crossover_{label}"] = values[0]
        medians = [median(k if k is not None else math.inf for k in v) for v in values]
        for i, (value, median_value) in enumerate(zip(values, medians)):
            if any(k is None for k in value) and median_value > 12:
                medians[i] = ">12"
        report.append(f"| {label} | Median | {medians[0]} | {medians[1]} |")
    report.extend(["", "None means no crossover in 12 RHS. Medians treat those pairs as right-censored.",
                   "", "## Costs through 12 RHS", "",
                   "| Load | Pair | Method | Shared prep (s) | Preconditioner setup (s) | PCG (s) | Residual check and surrounding overhead (s) | Discarded pilots (s) |",
                   "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"])
    pilots = {(r["cohort"], r["round"]): r for r in replay["runs"]
              if r["policy"] == "paired_pilots" and r["rhs"] == 12}
    for p in prep:
        label, pair = p["load"], p["pair"]
        shared = sum(float(p[k]) for k in ("mesh_s", "assembly_and_first_rhs_s", "extra_rhs_s"))
        pilot = pilots[label, pair]
        for method in METHODS:
            row = cohorts[label][pair, method, 12]
            setup, pcg_all, wall = (float(row[k]) for k in ("setup_s", *COSTS))
            discarded = f"{pilot['pilot_overhead_s']:.6g}" if method == pilot["chosen"] else "—"
            report.append(f"| {label} | {pair} | {method} | {shared:.6g} | {setup:.6g} | "
                          f"{pcg_all - setup:.6g} | {wall - pcg_all:.6g} | {discarded} |")
    report.extend(["", f"Passed structural and residual checks. Maximum true relative residual {summary['max_residual']:.4g}.",
                   f"Other-process rows with positive SM utilization: {peer_samples}.",
                   "The residual column includes host work and synchronization surrounding the check.",
                   "Pairing controls GPU identity and order. One-second utilization samples may miss brief overlap.",
                   "The selection replay reuses the winning pilot and charges the two discarded pilots."])
    (root / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--from-csv", action="store_true", help="print crossovers from archived CSVs without writing files")
    args = parser.parse_args()
    if args.from_csv:
        cohorts = {label: group_csv(args.root / f"{label}_paired.csv") for label in COHORTS}
        print(json.dumps(crossings(cohorts), indent=2))
    else:
        print(json.dumps(analyze(args.root), indent=2))
