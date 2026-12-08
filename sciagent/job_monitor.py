"""Slurm batch script generator and live solver/resource health monitor."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


@dataclass(frozen=True)
class SlurmJobSpec:
    """Validated Slurm allocation and MFEM execution parameters."""

    job_name: str
    partition: str = "gpu-a100"
    nodes: int = 1
    ntasks_per_node: int = 2
    gpus_per_node: int = 2
    cpus_per_task: int = 8
    mem_gb: int = 64
    walltime: str = "02:00:00"
    executable: str = "./driver"
    args: tuple[str, ...] = ("scaling", "cuda", "64", "2", "lor-amg", "5")
    ompi_bin_dir: str = "/home/hby/a100-dual-20261209/ompi-cuda/bin"
    runtime_lib_dir: str = "/home/hby/mfem-weekly-a100-20261206.NJDnPjpY/runtime"
    gpu_aware_mpi: bool = False
    checkpoint_path: str | None = "ckpt/latest.bin"
    preempt_signal_seconds: int = 120


@dataclass(frozen=True)
class HealthAlert:
    """Structured anomaly detected from live solver output or GPU telemetry."""

    anomaly_type: str  # NAN_OR_INF | KRYLOV_STAGNATION | OUT_OF_MEMORY | MESH_INVERSION | WALLTIME_PREEMPTION
    severity: str      # critical | warning
    recommended_action: str
    evidence_line: str


def render_sbatch_script(spec: SlurmJobSpec) -> str:
    """Render a validated Slurm batch script with pre-timeout checkpoint signaling."""
    if spec.nodes < 1 or spec.ntasks_per_node < 1 or spec.gpus_per_node < 0:
        raise ValueError("Invalid Slurm topology counts")
    if not re.fullmatch(r"\d{2}:\d{2}:\d{2}", spec.walltime):
        raise ValueError("walltime must follow HH:MM:SS")
    if spec.gpus_per_node > 0 and spec.ntasks_per_node > spec.gpus_per_node:
        # Allow multi-rank only if intentional, keep binding clean
        pass

    total_tasks = spec.nodes * spec.ntasks_per_node
    arg_str = " ".join(spec.args)
    restart_hook = ""
    if spec.checkpoint_path:
        restart_hook = (
            f'RESTART_FLAG=""\n'
            f'if [[ -f "{spec.checkpoint_path}" ]]; then\n'
            f'    RESTART_FLAG="--restart-from {spec.checkpoint_path}"\n'
            f'fi\n'
        )
    else:
        restart_hook = 'RESTART_FLAG=""\n'

    gpu_aware_val = "1" if spec.gpu_aware_mpi else "0"
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={spec.job_name}",
        f"#SBATCH --partition={spec.partition}",
        f"#SBATCH --nodes={spec.nodes}",
        f"#SBATCH --ntasks-per-node={spec.ntasks_per_node}",
        f"#SBATCH --gpus-per-node={spec.gpus_per_node}",
        f"#SBATCH --cpus-per-task={spec.cpus_per_task}",
        f"#SBATCH --mem={spec.mem_gb}G",
        f"#SBATCH --time={spec.walltime}",
        f"#SBATCH --signal=B:USR1@{spec.preempt_signal_seconds}",
        f"#SBATCH --output=logs/{spec.job_name}_%j.out",
        f"#SBATCH --error=logs/{spec.job_name}_%j.err",
        "",
        "set -Eeuo pipefail",
        "mkdir -p logs ckpt",
        f'export PATH="{spec.ompi_bin_dir}:$PATH"',
        f'export LD_LIBRARY_PATH="{spec.runtime_lib_dir}:${{LD_LIBRARY_PATH:-}}"',
        f"export MFEM_GPU_AWARE_MPI={gpu_aware_val}",
        "",
        "on_preempt() {",
        '    echo "[SLURM] USR1 preemption signal received; requesting checkpoint flush"',
        "    if [[ -n \"${MPI_PID:-}\" ]]; then kill -USR1 \"$MPI_PID\" || true; fi",
        "}",
        "trap on_preempt USR1",
        "",
        restart_hook.rstrip("\n"),
        f'mpirun -np {total_tasks} --mca pml ob1 --mca btl self,smcuda,tcp "{spec.executable}" {arg_str} $RESTART_FLAG &',
        "MPI_PID=$!",
        "wait \"$MPI_PID\"",
    ]
    return "\n".join(lines) + "\n"


class JobHealthMonitor:
    """Stateful line-by-line detector for numerical blowup, stagnation, OOM, mesh inversion, and preemption."""

    def __init__(self, *, stagnation_window: int = 8, stagnation_rel_tol: float = 1e-3) -> None:
        self.stagnation_window = stagnation_window
        self.stagnation_rel_tol = stagnation_rel_tol
        self._residual_history: list[float] = []

    def inspect_line(self, line: str) -> list[HealthAlert]:
        alerts: list[HealthAlert] = []
        text = line.strip()
        if not text:
            return alerts

        # 1. NaN / Inf blowup
        if re.search(r"\b(?:nan|-nan|inf|-inf)\b", text, re.IGNORECASE) and any(
            kw in text.lower() for kw in ("residual", "norm", "error", "energy", "l2", "iter")
        ):
            alerts.append(
                HealthAlert(
                    anomaly_type="NAN_OR_INF",
                    severity="critical",
                    recommended_action="ABORT_AND_ROLLBACK_CHECKPOINT",
                    evidence_line=text,
                )
            )

        # 2. CUDA / Host OOM
        if re.search(r"(cuda.*out of memory|std::bad_alloc|cannot allocate memory|cudaErrorMemoryAllocation)", text, re.IGNORECASE):
            alerts.append(
                HealthAlert(
                    anomaly_type="OUT_OF_MEMORY",
                    severity="critical",
                    recommended_action="DOWNGRADE_TO_PARTIAL_ASSEMBLY_OR_MULTI_GPU",
                    evidence_line=text,
                )
            )

        # 3. Mesh inversion / non-positive Jacobian
        if re.search(r"(negative jacobian|inverted element|min_detJ\s*<=?\s*0|detJ\s*=\s*-)", text, re.IGNORECASE):
            alerts.append(
                HealthAlert(
                    anomaly_type="MESH_INVERSION",
                    severity="critical",
                    recommended_action="ABORT_SOLVE_AND_RUN_TMOP_UNTANGLER",
                    evidence_line=text,
                )
            )

        # 4. Preemption / walltime alert
        if re.search(r"(DUE TO TIME LIMIT|USR1 preemption signal|CHECKPOINT_FLUSH_REQUESTED)", text, re.IGNORECASE):
            alerts.append(
                HealthAlert(
                    anomaly_type="WALLTIME_PREEMPTION",
                    severity="warning",
                    recommended_action="FLUSH_CHECKPOINT_AND_REQUEUE",
                    evidence_line=text,
                )
            )

        # 5. Iterative solver residual stagnation tracking
        m = re.search(
            r"(?:residual|norm|res)\s*(?:=|:)?\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)",
            text,
            re.IGNORECASE,
        )
        if m and ("iter" in text.lower() or "residual" in text.lower()):
            val = float(m.group(1))
            if val > 0:
                self._residual_history.append(val)
                if len(self._residual_history) >= self.stagnation_window:
                    win = self._residual_history[-self.stagnation_window :]
                    hi, lo = max(win), min(win)
                    if hi > 1e-8 and (hi - lo) / hi < self.stagnation_rel_tol:
                        alerts.append(
                            HealthAlert(
                                anomaly_type="KRYLOV_STAGNATION",
                                severity="warning",
                                recommended_action="ESCALATE_PRECONDITIONER_OR_SWITCH_TO_GMRES",
                                evidence_line=text,
                            )
                        )
                        self._residual_history.clear()

        return alerts

    def scan_log(self, lines: Iterable[str]) -> list[HealthAlert]:
        found: list[HealthAlert] = []
        for line in lines:
            found.extend(self.inspect_line(line))
        return found
