"""Run all five Stage-2 A100 pillars (H(curl), H(div), DG, Nonlinear, Coupled) and verify offline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from experiments.stage2_multidiscretization_a100 import verify_stage2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--backend", default="cuda", choices=("cuda", "cpu"))
    args = parser.parse_args()

    root = args.output.resolve()
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "fields").mkdir(parents=True, exist_ok=True)

    for label, mode, n, order, variant in verify_stage2.cases():
        cmd = [str(args.binary), mode, args.backend, str(n), str(order), variant, str(root / "fields" / label)]
        log_path = root / "raw" / f"{label}.log"
        with log_path.open("w", encoding="utf-8") as handle:
            handle.write("command=" + " ".join(cmd) + "\n")
            handle.flush()
            subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, check=True)
        print(f"completed {label}", flush=True)

    verdict = verify_stage2.analyze(root)
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    with (root / "SHA256SUMS").open("w", encoding="ascii", newline="\n") as manifest:
        for p in paths:
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            manifest.write(f"{h.hexdigest()}  {p.relative_to(root).as_posix()}\n")

    print(json.dumps({"status": verdict["status"], "pillars": verdict["pillars"]}, indent=2))
    raise SystemExit(verdict["status"] != "DONE")


if __name__ == "__main__":
    main()
