"""Capture a fresh E1–E3 attempt on the dual A100 host."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from . import analyze_paired, analyze_scaling
from experiments.heat_a100 import verify_heat

CUDA_HOME = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-12.6"))
REPO = Path(__file__).resolve().parents[2]


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def capture(cmd, path):
    with path.open("x", encoding="utf-8") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, text=True)


def save_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def environment(root, build, binaries):
    folder = root / "env"
    folder.mkdir()
    commands = {
        "nvidia-smi-q.txt": ["nvidia-smi", "-q"],
        "gpus.csv": ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv"],
        "compute-processes-before.csv": [
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv"],
        "pmon-before.txt": ["nvidia-smi", "pmon", "-c", "10", "-s", "um"],
        "nvcc.txt": [str(CUDA_HOME / "bin" / "nvcc"), "--version"],
        "mpi.txt": ["mpirun", "--version"],
        "lscpu.txt": ["lscpu"],
        "free.txt": ["free", "-g"],
        "git-rev.txt": ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        "mfem-rev.txt": ["git", "-C", str(build / "mfem-src"), "rev-parse", "HEAD"],
        "cuda-topology.txt": ["nvidia-smi", "topo", "-m"],
    }
    for filename, cmd in commands.items():
        capture(cmd, folder / filename)
    if (build / "build.log").exists():
        shutil.copyfile(build / "build.log", folder / "build.log")
    archives = [build / "mfem-build" / "libmfem.a", build / "q8-archive" / "libmfem-q8.a",
                *sorted((build / "hypre-install" / "lib").glob("libHYPRE.*")), *binaries]
    capture(["sha256sum", *map(str, archives)], folder / "build-hashes.txt")
    header = build / "hypre-install" / "include" / "HYPRE_config.h"
    text = header.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if "GPU_AWARE_MPI" in line or "HYPRE_USING_CUDA" in line]
    (folder / "hypre-cuda-config.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if ("#define HYPRE_USING_CUDA" not in text
            or any(line.startswith("#define ") and "GPU_AWARE_MPI" in line for line in lines)):
        raise ValueError("HYPRE configuration differs from the frozen CUDA build")


def run_case(root, name, command, uuid, idle=False):
    path = root / "raw" / f"{name}.log"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "OMP_NUM_THREADS": "1"}
    line = shlex.join(["env", f"CUDA_VISIBLE_DEVICES={uuid}", "OMP_NUM_THREADS=1", *map(str, command)])
    with path.open("x", encoding="utf-8") as log:
        print(f"command={line}", file=log, flush=True)
        if idle:
            deadline = time.monotonic() + 300
            idle_since = None
            while time.monotonic() < deadline:
                query = ["nvidia-smi", "-i", uuid, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
                utilization = int(subprocess.check_output(query, text=True).strip())
                print(f"idle_poll,{utc()},{utilization}", file=log, flush=True)
                now = time.monotonic()
                if utilization <= 2:
                    if idle_since is None:
                        idle_since = now
                    if now - idle_since >= 5:
                        break
                else:
                    idle_since = None
                time.sleep(1)
            else:
                print("IDLE_GATE_MISSED after 300 seconds; continuing and preserving concurrent utilization",
                      file=log, flush=True)
        print(f"start_utc={utc()}", file=log, flush=True)
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        print(f"driver_pid={process.pid}", file=log, flush=True)
        try:
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            print(f"end_utc={utc()}", file=log, flush=True)
        print(f"exit_code={code}", file=log)
        if code:
            print(f"FAILED: {name}, exit code {code}", file=log)
    return code


@contextmanager
def monitors(root, **gpus):
    processes = []
    try:
        for label, index in gpus.items():
            command = ["stdbuf", "-oL", "nvidia-smi", "pmon", "-i", str(index), "-s", "um", "-d", "1", "-o", "DT"]
            with (root / f"gpu-{label}.log").open("x", encoding="utf-8") as log:
                processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        time.sleep(1.2)
        if any(process.poll() is not None for process in processes):
            raise RuntimeError("GPU process monitoring exited before capture")
        yield
        if any(process.poll() is not None for process in processes):
            raise RuntimeError("GPU process monitoring exited during capture")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def paired(root, driver, gpu):
    failures = []
    with monitors(root, A=gpu[0]):
        for pair, first in enumerate(analyze_paired.ORDER, 1):
            second = "localized" if first == "sine" else "sine"
            for order, label in enumerate((first, second), 1):
                name = f"{pair:02d}-{order}-{label}"
                if run_case(root, name, [driver, "multirhs", "cuda", "1", label], gpu[1], idle=True):
                    failures.append(name)
    if failures:
        raise ValueError("Failed captures: " + ", ".join(failures))
    raw = "\n".join(path.read_text(encoding="utf-8") for path in sorted((root / "raw").glob("*.log")))
    pids = {int(line.split("=")[1]) for line in raw.splitlines() if line.startswith("driver_pid=")}
    peer_rows = analyze_scaling.read_pmon(root / "gpu-A.log")
    peer_positive = sum(row["pid"] not in pids and (row["sm"] or 0) > 0 for row in peer_rows)
    result = analyze_paired.analyze(root, peer_positive)
    if "IDLE_GATE_MISSED" in raw:
        result["status"] = "PARTIAL"
        with (root / "REPORT.md").open("a", encoding="utf-8") as report:
            report.write("\nAt least one idle gate timed out. The raw logs identify the affected captures.\n")
    return result


def scaling(root, driver, a, b):
    failures = []
    with monitors(root, A=a[0], B=b[0]):
        for n, p in analyze_scaling.GRIDS:
            for method in analyze_scaling.METHODS:
                for ranks, mask in ((1, a[1]), (2, f"{a[1]},{b[1]}")):
                    name = f"q{p}-n{n}-{method}-np{ranks}"
                    cmd = ["mpirun", "--bind-to", "core", "-np", str(ranks),
                           driver, "scaling", "cuda", str(n), str(p), method, "5"]
                    if run_case(root, name, cmd, mask):
                        failures.append(name)
    if failures:
        raise ValueError("Failed captures: " + ", ".join(failures))
    return analyze_scaling.analyze(root)


def heat(root, driver, gpu):
    (root / "fields").mkdir()
    derivation = REPO / "experiments" / "heat_a100" / "derive_heat.py"
    (root / derivation.name).write_bytes(derivation.read_bytes())
    capture([sys.executable, str(derivation)], root / "derivation.txt")
    failures = []
    with monitors(root, B=gpu[0]):
        for label, n, p, dt, variant in verify_heat.cases():
            cmd = [driver, "cuda", str(n), str(p), str(dt), variant, root / "fields" / label]
            if run_case(root, label, cmd, gpu[1]):
                failures.append(label)
    if failures:
        raise ValueError("Failed captures: " + ", ".join(failures))
    return verify_heat.analyze(root)


def inventory(root):
    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    with (root / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as manifest:
        for path in paths:
            sha = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    sha.update(block)
            print(f"{sha.hexdigest()}  {path.relative_to(root).as_posix()}", file=manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuda-build", required=True, type=Path)
    parser.add_argument("--q8-driver", required=True, type=Path)
    parser.add_argument("--scaling-driver", required=True, type=Path)
    parser.add_argument("--heat-driver", required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    binaries = [path.resolve(strict=True) for path in (args.q8_driver, args.scaling_driver, args.heat_driver)]
    environment(root, args.cuda_build.resolve(), binaries)
    gpus = []
    for line in (root / "env" / "gpus.csv").read_text(encoding="utf-8").splitlines()[1:]:
        index, uuid, name, *_ = (field.strip() for field in line.split(","))
        if "A100" in name:
            gpus.append((int(index), uuid))
    if len(gpus) != 2:
        raise RuntimeError(f"Expected exactly two A100 GPUs, found {len(gpus)}")
    a, b = sorted(gpus)
    save_json(root / "env" / "gpu-assignment.json", {"A": a, "B": b})
    acceptance = {"e4": {"status": "SKIPPED"}, "notes":
                  "Temporal error uses a supplementary dt=1/2048 run on the frozen Q2 n=128 grid. "
                  "E2 measures total MPI-inclusive times and contains no instrumentation of host staging alone. "
                  "An E1 wait may time out after 300 seconds; such a result is marked PARTIAL."}
    for key, folder, fn, extra in (
        ("e1", "e1-q8-paired", paired, (a,)),
        ("e2", "e2-scaling", scaling, (a, b)),
        ("e3", "e3-heat", heat, (b,)),
    ):
        directory = root / folder
        (directory / "raw").mkdir(parents=True)
        print(f"{utc()} {key} starting", flush=True)
        try:
            result = fn(directory, binaries[int(key[1]) - 1], *extra)
        except Exception as exc:
            result = {"status": "FAILED", "reason": str(exc)}
            (directory / "FAILED").write_text(str(exc) + "\n", encoding="utf-8")
            if not (directory / "REPORT.md").exists():
                (directory / "REPORT.md").write_text(
                    f"# {key.upper()}\n\nCapture or analysis failed.\n\n{exc}\n"
                    "\nThe raw directory retains the recorded commands and solver output.\n", encoding="utf-8")
        raw_paths = sorted((directory / "raw").glob("*.log"))
        commands = []
        for path in raw_paths:
            with path.open(encoding="utf-8") as handle:
                first = handle.readline().strip()
            if first.startswith("command="):
                commands.append(first.removeprefix("command="))
        if commands:
            with (directory / "REPORT.md").open("a", encoding="utf-8") as handle:
                handle.write("\n## Captured commands\n\n\`\`\`bash\n" + "\n".join(commands) + "\n\`\`\`\n")
        acceptance[key] = result
        print(f"{utc()} {key} {result['status']}", flush=True)
    save_json(root / "ACCEPTANCE.json", acceptance)
    inventory(root)
    raise SystemExit(any(acceptance[key]["status"] != "DONE" for key in ("e1", "e2", "e3")))


if __name__ == "__main__":
    main()
