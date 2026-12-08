"""Check the raw rank records and compare the one- and two-GPU timings."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from .analyze_localized import write_csv

GRIDS = ((48, 2), (64, 2), (24, 4), (32, 4))
METHODS = ("jacobi", "lor-amg")
TIMES = ("mesh_s", "assembly_s", "setup_s", "first_s", "reused_s", "end_to_end_s")
FIELDS = ("method", "n", "p", "np", "repeat", "rank", "device", "pid", "dofs", *TIMES,
          "first_iterations", "first_residual", "reused_iterations", "reused_residual", "l2")


def read_pmon(path):
    columns = None
    samples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.lstrip("# ").split()
        if line.startswith("#") and {"gpu", "pid", "sm", "fb"}.issubset(fields):
            columns = fields
        if not line.startswith("#") and columns and len(fields) >= len(columns):
            row = dict(zip(columns, fields))
            if row["pid"].isdigit():
                samples.append({key: int(row[key]) if row[key].isdigit() else None
                                for key in ("gpu", "pid", "sm", "fb")})
    if columns is None:
        raise ValueError(f"Missing pmon column names in {path}")
    return samples


def read_case(path, n, p, method, ranks):
    groups = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("scaling,"):
            continue
        fields = line.split(",")[1:]
        if len(fields) != len(FIELDS):
            raise ValueError(f"Incorrect record length in {path}")
        row = dict(zip(FIELDS, fields))
        for key in ("n", "p", "np", "repeat", "rank", "device", "pid", "dofs", "first_iterations", "reused_iterations"):
            row[key] = int(row[key])
        for key in (*TIMES, "l2", "first_residual", "reused_residual"):
            row[key] = float(row[key])
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f"Invalid {key} in {path}: {row[key]}")
        key = row["repeat"], row["rank"]
        if key in groups or (row["n"], row["p"], row["method"], row["np"]) != (n, p, method, ranks):
            raise ValueError(f"Unexpected rank record in {path}: {row}")
        groups[key] = row
    if set(groups) != {(rep, rank) for rep in range(6) for rank in range(-1, ranks)}:
        raise ValueError(f"Expected one warm-up, five formal repetitions and every rank in {path}")
    for rep in range(6):
        maxima = groups[rep, -1]
        for key in TIMES:
            if maxima[key] != max(groups[rep, rank][key] for rank in range(ranks)):
                raise ValueError(f"MPI maximum for {key} disagrees with rank records in {path}")
        if {groups[rep, rank]["device"] for rank in range(ranks)} != set(range(ranks)):
            raise ValueError(f"Invalid device mapping in {path}")
    return list(groups.values())


def analyze(root):
    gpu_samples = {letter: read_pmon(root / f"gpu-{letter}.log") for letter in ("A", "B")}
    records = []
    cases = []
    verdict = {"status": "DONE", "dofs_match": True, "max_rel_l2_diff": 0.0, "cases": cases}
    report = ["# E2 — One- and two-A100 strong scaling", "",
              "Unit cube, zero Dirichlet data, fixed-mode manufactured solution, PA, FP64, PCG at 1e-12.",
              "Q2 n=48/64, Q4 n=24/32, Jacobi and LOR-AMG. One warm-up and five formal repetitions.",
              "Each raw log includes the exact command and MPI rank records. Timings below are medians of rank maxima.",
              "End-to-end covers mesh creation through first true-residual check and includes interphase barriers.",
              "", "| Q | n | Method | DOFs | First solve speedup / efficiency | Reuse speedup / efficiency | End-to-end speedup / efficiency | GPU peak MiB (1 / 2 ranks) | L² rel. diff | Iteration diff | Result |",
              "| ---: | ---: | --- | ---: | --- | --- | --- | --- | ---: | ---: | --- |"]
    for n, p in GRIDS:
        for method in METHODS:
            times = {}
            peaks = {}
            by_rank_count = {}
            for ranks in (1, 2):
                path = root / "raw" / f"q{p}-n{n}-{method}-np{ranks}.log"
                rows = read_case(path, n, p, method, ranks)
                records.extend(rows)
                maxima = sorted((row for row in rows if row["rank"] == -1), key=lambda row: row["repeat"])
                times[ranks] = {key: median(row[key] for row in maxima[1:]) for key in TIMES}
                by_rank_count[ranks] = maxima
                peaks[ranks] = {}
                for device, letter in enumerate(("A", "B")[:ranks]):
                    pids = {row["pid"] for row in rows if row["device"] == device}
                    peaks[ranks][letter] = max((sample["fb"] for sample in gpu_samples[letter]
                                                if sample["pid"] in pids and sample["fb"] is not None),
                                               default=None)

            comparisons = list(zip(by_rank_count[1], by_rank_count[2]))
            dofs = (n*p + 1)**3
            matching = all(one["dofs"] == two["dofs"] == dofs for one, two in comparisons)
            rel_diff = max(abs(one["l2"] - two["l2"]) / one["l2"] for one, two in comparisons)
            iteration_diff = max(abs(one[key] - two[key]) for one, two in comparisons
                                 for key in ("first_iterations", "reused_iterations"))
            max_residual = max(row[key] for rows in by_rank_count.values() for row in rows
                               for key in ("first_residual", "reused_residual"))
            scaling = {key: {"speedup": times[1][key] / times[2][key],
                             "efficiency": times[1][key] / (2 * times[2][key])}
                       for key in ("first_s", "reused_s", "end_to_end_s")}
            passed = matching and rel_diff <= 1e-8 and iteration_diff <= 2 and max_residual <= 3e-10
            cases.append({"n": n, "p": p, "method": method, "dofs": dofs, "dofs_match": matching,
                          "max_rel_l2_diff": rel_diff, "max_iteration_diff": iteration_diff,
                          "max_residual": max_residual, "times": times, "speedup_efficiency": scaling,
                          "peak_gpu_mib": peaks, "passed": passed})
            verdict["dofs_match"] &= matching
            verdict["max_rel_l2_diff"] = max(verdict["max_rel_l2_diff"], rel_diff)
            if not passed:
                verdict["status"] = "FAILED"
            fractions = " | ".join(f"{s['speedup']:.3f}× / {s['efficiency']:.1%}" for s in scaling.values())
            report.append(f"| {p} | {n} | {method} | {dofs} | {fractions} | {peaks[1]} / {peaks[2]} | "
                          f"{rel_diff:.3g} | {iteration_diff} | {'PASS' if passed else 'FAIL'} |")
    write_csv(root / "scaling.csv", FIELDS, records)
    report.extend(["", "GPU memory is the maximum sampled framebuffer allocation for the benchmark PIDs.",
                   "Missing samples remain empty. One-second sampling can miss short peaks.",
                   "HYPRE GPU-aware MPI is off in this build. Host staging is in the measured wall time.",
                   "This experiment includes MPI communication and host staging in aggregate solve times. "
                   "It does not separately measure their share or attribute an observed efficiency loss to either.",
                   f"Overall result: {verdict['status']}."])
    (root / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(analyze(parser.parse_args().root), indent=2))
