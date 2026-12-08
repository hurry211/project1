"""Unit tests for Slurm script generation and live job health monitoring."""

from sciagent.job_monitor import JobHealthMonitor, SlurmJobSpec, render_sbatch_script


def test_render_sbatch_script_directives() -> None:
    spec = SlurmJobSpec(job_name="a100_scaling", gpus_per_node=2, ntasks_per_node=2, gpu_aware_mpi=True)
    text = render_sbatch_script(spec)
    assert "#SBATCH --job-name=a100_scaling" in text
    assert "#SBATCH --gpus-per-node=2" in text
    assert "#SBATCH --signal=B:USR1@120" in text
    assert "export MFEM_GPU_AWARE_MPI=1" in text
    assert "mpirun -np 2" in text


def test_job_health_monitor_detects_all_five_anomalies() -> None:
    monitor = JobHealthMonitor(stagnation_window=5, stagnation_rel_tol=1e-3)
    log_lines = [
        "Iteration 1 : ||r|| residual = 1.0000e-01",
        "Iteration 2 : ||r|| residual = 1.0000e-01",
        "Iteration 3 : ||r|| residual = 9.9990e-02",
        "Iteration 4 : ||r|| residual = 9.9980e-02",
        "Iteration 5 : ||r|| residual = 9.9970e-02",
        "Iteration 6 : residual = NaN",
        "FATAL: cudaErrorMemoryAllocation: CUDA out of memory",
        "ERROR: Negative Jacobian detected, min_detJ = -0.042",
        "[SLURM] USR1 preemption signal received; requesting checkpoint flush",
    ]
    alerts = monitor.scan_log(log_lines)
    kinds = {a.anomaly_type for a in alerts}
    assert kinds == {
        "KRYLOV_STAGNATION",
        "NAN_OR_INF",
        "OUT_OF_MEMORY",
        "MESH_INVERSION",
        "WALLTIME_PREEMPTION",
    }
