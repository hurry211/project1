"""Replay the uniform Q2 CPU/A100 timing comparison."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

from .run import trial, verify_amr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exe = str(args.bin.resolve(strict=True))
    output = args.out.resolve()
    output.mkdir(parents=True)
    with (output / "delivery.csv").open("w", newline="") as data:
        writer = csv.writer(data)
        writer.writerow(["round", "backend", "wall_s", "verification_s", "l2",
                         "independent_residual", "dofs"])
        for repetition in range(6):
            backends = ("cpu", "cuda") if repetition % 2 == 0 else ("cuda", "cpu")
            for backend in backends:
                tag = f"{backend}-{repetition}"
                field = f"{tag}.dat"
                wall, _, _ = trial([exe, "amr", backend, "uniform", "-", field],
                                   output, f"{tag}.log")
                start = perf_counter()
                verified = verify_amr(output / field)
                verify_s = perf_counter() - start
                writer.writerow([repetition, backend, wall, verify_s, verified["verified_l2"],
                                 verified["independent_residual"], verified["verified_dofs"]])
                data.flush()


if __name__ == "__main__":
    main()
