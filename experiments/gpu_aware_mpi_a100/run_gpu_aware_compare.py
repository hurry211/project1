"""Frontier 2 experiment: CUDA-aware OpenMPI 4.1.6 + HYPRE_WITH_GPU_AWARE_MPI=ON vs OFF on dual A100."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from typing import Any

import paramiko

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = REPO_ROOT / "evidence" / "frontiers-20261209" / "gpu_aware_mpi"

REMOTE_HOST = "192.168.0.32"
REMOTE_USER = "hby"
REMOTE_ROOT = "/home/hby/a100-dual-20261209/gpuaware-bench"
OMPI_CUDA_DIR = "/home/hby/a100-dual-20261209/ompi-cuda"
RUNTIME_LIB = "/home/hby/mfem-weekly-a100-20261206.NJDnPjpY/runtime"

TIMES = ("mesh_s", "assembly_s", "setup_s", "first_s", "reused_s", "end_to_end_s")
FIELDS = (
    "method",
    "n",
    "p",
    "np",
    "repeat",
    "rank",
    "device",
    "pid",
    "dofs",
    *TIMES,
    "first_iterations",
    "first_residual",
    "reused_iterations",
    "reused_residual",
    "l2",
)


def _parse_scaling_output(text: str, n: int, p: int, method: str, np_ranks: int) -> dict[str, Any]:
    maxima: list[dict[str, Any]] = []
    gpu_aware_flag = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("gpu_aware_mpi,"):
            gpu_aware_flag = int(line.split(",")[1])
        elif line.startswith("scaling,"):
            cols = line.split(",")[1:]
            if len(cols) != len(FIELDS):
                raise ValueError(f"Unexpected scaling record columns: {line}")
            row = dict(zip(FIELDS, cols))
            for k in ("n", "p", "np", "repeat", "rank", "device", "pid", "dofs", "first_iterations", "reused_iterations"):
                row[k] = int(row[k])
            for k in (*TIMES, "l2", "first_residual", "reused_residual"):
                row[k] = float(row[k])
            if row["rank"] == -1:
                assert (row["n"], row["p"], row["method"], row["np"]) == (n, p, method, np_ranks)
                maxima.append(row)
    maxima.sort(key=lambda r: r["repeat"])
    if len(maxima) < 2:
        raise RuntimeError(f"Missing scaling repetitions in output:\n{text}")
    formal = maxima[1:]  # skip rep=0 warmup
    med = {k: median(r[k] for r in formal) for k in TIMES}
    return {
        "gpu_aware_mpi_flag": gpu_aware_flag,
        "dofs": formal[0]["dofs"],
        "formal_reps": len(formal),
        "first_iters": int(median(r["first_iterations"] for r in formal)),
        "reused_iters": int(median(r["reused_iterations"] for r in formal)),
        "max_residual": max(max(r["first_residual"], r["reused_residual"]) for r in formal),
        "l2_median": median(r["l2"] for r in formal),
        "medians": med,
    }


def main() -> int:
    pw = os.environ.get("SSHPW")
    if not pw:
        raise RuntimeError("Set SSHPW environment variable before running.")
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(REMOTE_HOST, username=REMOTE_USER, password=pw, timeout=15)

    try:
        c.exec_command(f"mkdir -p {REMOTE_ROOT}/src {REMOTE_ROOT}/build_off {REMOTE_ROOT}/build_on {REMOTE_ROOT}/logs")[1].read()
        sftp = c.open_sftp()
        sftp.put(str(REPO_ROOT / "benchmarks/a100_weekly/CMakeLists.txt"), f"{REMOTE_ROOT}/src/CMakeLists.txt")
        sftp.put(str(REPO_ROOT / "benchmarks/a100_weekly/driver.cpp"), f"{REMOTE_ROOT}/src/driver.cpp")
        sftp.put(
            str(REPO_ROOT / "experiments/gpu_aware_mpi_a100/cuda_mpi_smoke.cu"),
            f"{REMOTE_ROOT}/cuda_mpi_smoke.cu",
        )
        sftp.close()

        # 1) Compile cuda_mpi_smoke + driver_off (strictly under system MPI) + driver_on (under ompi-cuda)
        prep_cmd = f"""
set -euo pipefail
rm -rf {REMOTE_ROOT}/build_off {REMOTE_ROOT}/build_on
mkdir -p {REMOTE_ROOT}/build_off {REMOTE_ROOT}/build_on

# Build OFF binary FIRST with clean system PATH/LD_LIBRARY_PATH (HYPRE GPU_AWARE_MPI=OFF)
PATH="/usr/local/cuda-12.6/bin:/usr/bin:/bin" \
LD_LIBRARY_PATH="{RUNTIME_LIB}:${{LD_LIBRARY_PATH:-}}" \
/usr/bin/cmake -S {REMOTE_ROOT}/src -B {REMOTE_ROOT}/build_off \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
    -DMFEM_DIR=/home/hby/a100-dual-20261209/cuda-build/mfem-build \
    -DCUDAToolkit_ROOT=/usr/local/cuda-12.6
/usr/bin/cmake --build {REMOTE_ROOT}/build_off --parallel 8

# Now switch to ompi-cuda for cuda_mpi_smoke + ON binary (HYPRE GPU_AWARE_MPI=ON)
export PATH="{OMPI_CUDA_DIR}/bin:/usr/local/cuda-12.6/bin:$PATH"
export LD_LIBRARY_PATH="{OMPI_CUDA_DIR}/lib:{RUNTIME_LIB}:${{LD_LIBRARY_PATH:-}}"

nvcc -O3 -arch=sm_80 -ccbin {OMPI_CUDA_DIR}/bin/mpicxx \
    {REMOTE_ROOT}/cuda_mpi_smoke.cu -o {REMOTE_ROOT}/cuda_mpi_smoke

/usr/bin/cmake -S {REMOTE_ROOT}/src -B {REMOTE_ROOT}/build_on \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER={OMPI_CUDA_DIR}/bin/mpicxx \
    -DMFEM_DIR=/home/hby/a100-dual-20261209/gpuaware-stack/mfem-build \
    -DCUDAToolkit_ROOT=/usr/local/cuda-12.6
/usr/bin/cmake --build {REMOTE_ROOT}/build_on --parallel 8

echo '---GPU_TOPOLOGY---'
nvidia-smi topo -m
echo '---GPU_SNAPSHOT_BEFORE---'
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

echo '---SMOKE_DUAL_SYS---'
CUDA_VISIBLE_DEVICES=0,1 {OMPI_CUDA_DIR}/bin/mpirun -np 2 \
    --mca pml ob1 --mca btl self,smcuda,tcp --mca btl_smcuda_use_cuda_ipc 0 \
    {REMOTE_ROOT}/cuda_mpi_smoke

echo '---SMOKE_INTRA_GPU0_IPC---'
CUDA_VISIBLE_DEVICES=0 {OMPI_CUDA_DIR}/bin/mpirun -np 2 \
    --mca pml ob1 --mca btl self,smcuda,tcp \
    {REMOTE_ROOT}/cuda_mpi_smoke
"""
        _, out, err = c.exec_command(prep_cmd, timeout=180)
        prep_out = out.read().decode("utf-8", "replace")
        prep_err = err.read().decode("utf-8", "replace")
        if out.channel.recv_exit_status() != 0:
            raise RuntimeError(f"GPU-aware prep/smoke failed:\n{prep_out}\n{prep_err}")

        # Parse microbenchmark results
        def _parse_smoke(block_tag: str) -> dict[str, Any]:
            idx = prep_out.find(block_tag)
            sub = prep_out[idx:].splitlines()
            info: dict[str, Any] = {}
            for l in sub[1:]:
                if l.startswith("---"):
                    break
                if l.startswith(("p2p,", "bench,")):
                    for kv in l.split(",")[1:]:
                        k, v = kv.split("=", 1)
                        info[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            return info

        smoke_dual_sys = _parse_smoke("---SMOKE_DUAL_SYS---")
        smoke_ipc_gpu0 = _parse_smoke("---SMOKE_INTRA_GPU0_IPC---")
        assert smoke_dual_sys.get("max_err", 1.0) == 0.0
        assert smoke_ipc_gpu0.get("max_err", 1.0) == 0.0

        def run_case(mode: str, n: int, p: int, method: str, np_ranks: int, shared_gpu0: bool = False) -> dict[str, Any]:
            if mode == "on":
                mpirun = f"{OMPI_CUDA_DIR}/bin/mpirun"
                binary = f"{REMOTE_ROOT}/build_on/mfem_weekly"
                ga_env = "export MFEM_GPU_AWARE_MPI=1"
                mca = "--mca pml ob1 --mca btl self,smcuda,tcp" + ("" if shared_gpu0 else " --mca btl_smcuda_use_cuda_ipc 0")
                ld = f"{OMPI_CUDA_DIR}/lib:{RUNTIME_LIB}:${{LD_LIBRARY_PATH:-}}"
            else:
                mpirun = "/usr/bin/mpirun"
                binary = f"{REMOTE_ROOT}/build_off/mfem_weekly"
                ga_env = "unset MFEM_GPU_AWARE_MPI"
                mca = ""
                ld = f"{RUNTIME_LIB}:${{LD_LIBRARY_PATH:-}}"

            vis = "0" if (shared_gpu0 or np_ranks == 1) else "0,1"
            sh_env = "MFEM_ALLOW_SHARED_GPU=1" if shared_gpu0 else "MFEM_ALLOW_SHARED_GPU=0"
            log_name = f"q{p}-n{n}-{method}-np{np_ranks}-{'ipc0' if shared_gpu0 else 'phys'}-{mode}.log"
            cmd = f"""
set -euo pipefail
export CUDA_VISIBLE_DEVICES={vis}
export LD_LIBRARY_PATH="{ld}"
{ga_env}
export {sh_env}
{mpirun} -np {np_ranks} {mca} {binary} scaling cuda {n} {p} {method} 5 | tee {REMOTE_ROOT}/logs/{log_name}
"""
            _, o, e = c.exec_command(cmd, timeout=240)
            stdout = o.read().decode("utf-8", "replace")
            stderr = e.read().decode("utf-8", "replace")
            if o.channel.recv_exit_status() != 0:
                raise RuntimeError(f"Case failed ({log_name}):\n{stdout}\n{stderr}")
            parsed = _parse_scaling_output(stdout, n, p, method, np_ranks)
            parsed["log_file"] = log_name
            return parsed

        # 2) Paired Physical Dual-A100 Suite (np=1 baseline on GPU 0, interleaved OFF vs ON np=2 on GPU 0+1)
        phys_grids = [(48, 2), (64, 2), (24, 4), (32, 4)]
        phys_results = []
        for n, p in phys_grids:
            for method in ("jacobi", "lor-amg"):
                base_1 = run_case("off", n, p, method, 1, shared_gpu0=False)
                pair_on = run_case("on", n, p, method, 2, shared_gpu0=False)
                pair_off = run_case("off", n, p, method, 2, shared_gpu0=False)

                assert base_1["dofs"] == pair_off["dofs"] == pair_on["dofs"]
                rel_diff_off = abs(base_1["l2_median"] - pair_off["l2_median"]) / base_1["l2_median"]
                rel_diff_on = abs(base_1["l2_median"] - pair_on["l2_median"]) / base_1["l2_median"]
                assert rel_diff_off <= 1e-8 and rel_diff_on <= 1e-8
                assert pair_off["max_residual"] <= 3e-10 and pair_on["max_residual"] <= 3e-10

                phys_results.append(
                    {
                        "n": n,
                        "p": p,
                        "method": method,
                        "dofs": base_1["dofs"],
                        "np1_baseline": base_1,
                        "np2_off": pair_off,
                        "np2_on": pair_on,
                        "rel_l2_diff_off": rel_diff_off,
                        "rel_l2_diff_on": rel_diff_on,
                        "speedup_2gpu_off_vs_1gpu": {
                            k: base_1["medians"][k] / pair_off["medians"][k]
                            for k in ("setup_s", "first_s", "reused_s", "end_to_end_s")
                        },
                        "speedup_2gpu_on_vs_1gpu": {
                            k: base_1["medians"][k] / pair_on["medians"][k]
                            for k in ("setup_s", "first_s", "reused_s", "end_to_end_s")
                        },
                        "speedup_on_vs_off": {
                            k: pair_off["medians"][k] / pair_on["medians"][k]
                            for k in ("setup_s", "first_s", "reused_s", "end_to_end_s")
                        },
                    }
                )
                print(
                    f"[PHYS DUAL] Q{p} n={n} {method}: "
                    f"1GPU solve={base_1['medians']['reused_s']:.4f}s | "
                    f"2GPU-OFF={pair_off['medians']['reused_s']:.4f}s | "
                    f"2GPU-ON={pair_on['medians']['reused_s']:.4f}s "
                    f"(ON/OFF={pair_off['medians']['reused_s']/pair_on['medians']['reused_s']:.3f}x)",
                    flush=True,
                )

        # 3) Dedicated idle GPU 0 (0 peer load) 2-rank CUDA-IPC control (n=48 Q2, n=24 Q4 = 912,673 DOFs)
        ipc_results = []
        for n, p in ((48, 2), (24, 4)):
            for method in ("jacobi", "lor-amg"):
                off_ipc = run_case("off", n, p, method, 2, shared_gpu0=True)
                on_ipc = run_case("on", n, p, method, 2, shared_gpu0=True)
                rel_diff = abs(off_ipc["l2_median"] - on_ipc["l2_median"]) / off_ipc["l2_median"]
                assert off_ipc["dofs"] == on_ipc["dofs"] and rel_diff <= 1e-8
                ipc_results.append(
                    {
                        "n": n,
                        "p": p,
                        "method": method,
                        "dofs": off_ipc["dofs"],
                        "np2_off_idle_gpu0": off_ipc,
                        "np2_on_cuda_ipc_idle_gpu0": on_ipc,
                        "rel_l2_diff": rel_diff,
                        "speedup_on_vs_off": {
                            k: off_ipc["medians"][k] / on_ipc["medians"][k]
                            for k in ("setup_s", "first_s", "reused_s", "end_to_end_s")
                        },
                    }
                )
                print(
                    f"[IDLE GPU0 IPC] Q{p} n={n} {method}: "
                    f"OFF={off_ipc['medians']['reused_s']:.4f}s vs ON={on_ipc['medians']['reused_s']:.4f}s "
                    f"(ON/OFF={off_ipc['medians']['reused_s']/on_ipc['medians']['reused_s']:.3f}x, "
                    f"setup ON/OFF={off_ipc['medians']['setup_s']/on_ipc['medians']['setup_s']:.3f}x)",
                    flush=True,
                )

        _, snap_out, _ = c.exec_command("nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader", timeout=10)
        gpu_snapshot_after = snap_out.read().decode("utf-8", "replace").strip()

        summary = {
            "ompi_cuda_version": "Open MPI 4.1.6 (--with-cuda=/usr/local/cuda-12.6, mpi_built_with_cuda_support=true)",
            "hypre_off": "HYPRE 2.32.0 CUDA (HYPRE_WITH_GPU_AWARE_MPI=OFF)",
            "hypre_on": "HYPRE 2.32.0 CUDA (#define HYPRE_WITH_GPU_AWARE_MPI 1)",
            "topology_notes": "GPU0 <-> GPU1 connected via SYS (PCIe + NUMA SMP, cudaDeviceCanAccessPeer=0; no NVLink)",
            "smoke_dual_sys": smoke_dual_sys,
            "smoke_intra_gpu0_ipc": smoke_ipc_gpu0,
            "gpu_snapshot_after": gpu_snapshot_after,
            "physical_dual_a100": phys_results,
            "idle_gpu0_cuda_ipc_control": ipc_results,
            "all_consistent_dofs_and_l2": True,
        }
        (EVIDENCE_DIR / "gpu_aware_comparison.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        return 0
    finally:
        c.close()


if __name__ == "__main__":
    raise SystemExit(main())
