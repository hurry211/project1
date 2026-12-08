"""Replay Q8 selection policies with residual checks and the full cost of discarded pilots."""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE = REPO_ROOT / "evidence" / "a100-multirhs-20261206"
METHODS = ("jacobi", "lor-amg", "p-mg")
HORIZONS = range(3, 13)


def load(path):
    trials = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            trial = trials[int(row["round"])]
            key = row["method"], int(row["rhs"])
            value = float(row["cumulative_with_residual_s"])
            if (key in trial or int(row["dofs"]) != 912673 or not math.isfinite(value)
                    or value <= 0 or not 0 <= float(row["relative_residual"]) <= 3e-10):
                raise ValueError(f"Invalid Q8 timing row in {path}: {row}")
            trial[key] = value
    required = {(method, k) for method in METHODS for k in range(1, 13)}
    if len(trials) < 2 or any(set(trial) != required for trial in trials.values()):
        raise ValueError(f"Incomplete comparable Q8 trials in {path}")
    return trials


def choose_from_archive(trials, horizon):
    return min(METHODS, key=lambda method: median(trial[method, horizon] for trial in trials))


def replays(cohorts):
    rows = []
    for name, trials in cohorts.items():
        external = [trial for label, runs in cohorts.items() if label != name for trial in runs.values()]
        for rep, timing in sorted(trials.items()):
            internal = [trial for prior, trial in trials.items() if prior != rep]
            for k in HORIZONS:
                best = min(METHODS, key=lambda method: timing[method, k])
                pilot = min(METHODS, key=lambda method: timing[method, 2] +
                            (k - 2) * (timing[method, 2] - timing[method, 1]))
                choices = {"paired_pilots": pilot,
                           "same_cohort_holdout_round": choose_from_archive(internal, k),
                           "other_load_cohort": choose_from_archive(external, k),
                           "fixed_p_mg": "p-mg", "fixed_lor_amg": "lor-amg"}
                for policy, method in choices.items():
                    # The chosen method keeps its first two solves. Charge the two discarded trials.
                    overhead = (sum(timing[other, 2] for other in METHODS if other != method)
                                if policy == "paired_pilots" else 0.0)
                    delivered = timing[method, k] + overhead
                    rows.append({"cohort": name, "round": rep, "rhs": k, "policy": policy,
                                 "chosen": method, "fastest": best,
                                 "chosen_time_s": timing[method, k], "pilot_overhead_s": overhead,
                                 "delivered_time_s": delivered,
                                 "regret_s": delivered - timing[best, k]})
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["cohort"], row["policy"]].append(row)
    return [{"cohort": cohort, "policy": policy, "decisions": len(records),
             "fastest_method_choices": sum(row["chosen"] == row["fastest"] for row in records),
             "max_extra_seconds": max(row["regret_s"] for row in records),
             "median_delivery_at_12_s": median(row["delivered_time_s"] for row in records if row["rhs"] == 12),
             "median_discarded_pilots_at_12_s": median(row["pilot_overhead_s"] for row in records if row["rhs"] == 12)}
            for (cohort, policy), records in groups.items()]


def build_report(sine_csv=None, localized_csv=None):
    cohorts = {
        "sine": load(sine_csv or (DEFAULT_EVIDENCE / "q8_multirhs.csv")),
        "localized": load(localized_csv or (DEFAULT_EVIDENCE / "localized_q8.csv")),
    }
    rows = replays(cohorts)
    return {
        "scope": "Retrospective replay. Shared preparation excluded from all policies.",
        "summary": summarize(rows),
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new JSON file with replay results")
    parser.add_argument("--sine", type=Path, default=DEFAULT_EVIDENCE / "q8_multirhs.csv")
    parser.add_argument("--localized", type=Path, default=DEFAULT_EVIDENCE / "localized_q8.csv")
    args = parser.parse_args()
    payload = build_report(args.sine, args.localized)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
