# E2 — One- and two-A100 strong scaling

Unit cube, zero Dirichlet data, fixed-mode manufactured solution, PA, FP64, PCG at 1e-12.
Q2 n=48/64, Q4 n=24/32, Jacobi and LOR-AMG. One warm-up and five formal repetitions.
Each raw log includes the exact command and MPI rank records. Timings below are medians of rank maxima.
End-to-end covers mesh creation through first true-residual check and includes interphase barriers.

| Q | n | Method | DOFs | First solve speedup / efficiency | Reuse speedup / efficiency | End-to-end speedup / efficiency | GPU peak MiB (1 / 2 ranks) | L² rel. diff | Iteration diff | Result |
| ---: | ---: | --- | ---: | --- | --- | --- | --- | ---: | ---: | --- |
| 2 | 48 | jacobi | 912673 | 0.990× / 49.5% | 0.961× / 48.0% | 1.923× / 96.1% | {'A': 1470} / {'A': 982, 'B': 984} | 9.4e-14 | 0 | PASS |
| 2 | 48 | lor-amg | 912673 | 0.558× / 27.9% | 0.464× / 23.2% | 1.979× / 99.0% | {'A': 3610} / {'A': 2474, 'B': 2572} | 4.02e-13 | 0 | PASS |
| 2 | 64 | jacobi | 2146689 | 1.623× / 81.2% | 1.638× / 81.9% | 1.977× / 98.9% | {'A': 2762} / {'A': 1690, 'B': 1726} | 1.48e-12 | 0 | PASS |
| 2 | 64 | lor-amg | 2146689 | 0.648× / 32.4% | 0.647× / 32.4% | 1.943× / 97.1% | {'A': 7168} / {'A': 4662, 'B': 4114} | 1.32e-12 | 0 | PASS |
| 4 | 24 | jacobi | 912673 | 1.061× / 53.1% | 1.087× / 54.3% | 2.476× / 123.8% | {'A': 968} / {'A': 734, 'B': 734} | 1.33e-13 | 0 | PASS |
| 4 | 24 | lor-amg | 912673 | 0.675× / 33.8% | 0.589× / 29.4% | 1.956× / 97.8% | {'A': 2830} / {'A': 2164, 'B': 2302} | 8.15e-12 | 0 | PASS |
| 4 | 32 | jacobi | 2146689 | 1.358× / 67.9% | 1.367× / 68.3% | 2.002× / 100.1% | {'A': 1624} / {'A': 1122, 'B': 1124} | 6.7e-13 | 0 | PASS |
| 4 | 32 | lor-amg | 2146689 | 0.574× / 28.7% | 0.530× / 26.5% | 1.929× / 96.4% | {'A': 4924} / {'A': 3376, 'B': 3360} | 1.87e-11 | 0 | PASS |

GPU memory is the maximum sampled framebuffer allocation for the benchmark PIDs.
Missing samples remain empty. One-second sampling can miss short peaks.
HYPRE GPU-aware MPI is off in this build. Host staging is in the measured wall time.
This experiment includes MPI communication and host staging in aggregate solve times. It does not separately measure their share or attribute an observed efficiency loss to either.
Overall result: DONE.

## Captured commands

```bash
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 mpirun --bind-to core -np 1 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 48 2 jacobi 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55,GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 mpirun --bind-to core -np 2 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 48 2 jacobi 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 mpirun --bind-to core -np 1 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 48 2 lor-amg 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55,GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 mpirun --bind-to core -np 2 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 48 2 lor-amg 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 mpirun --bind-to core -np 1 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 64 2 jacobi 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55,GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 mpirun --bind-to core -np 2 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 64 2 jacobi 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 mpirun --bind-to core -np 1 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 64 2 lor-amg 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55,GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 mpirun --bind-to core -np 2 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 64 2 lor-amg 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 mpirun --bind-to core -np 1 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 24 4 jacobi 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55,GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 mpirun --bind-to core -np 2 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 24 4 jacobi 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 mpirun --bind-to core -np 1 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 24 4 lor-amg 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55,GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 mpirun --bind-to core -np 2 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 24 4 lor-amg 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 mpirun --bind-to core -np 1 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 32 4 jacobi 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55,GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 mpirun --bind-to core -np 2 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 32 4 jacobi 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 mpirun --bind-to core -np 1 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 32 4 lor-amg 5
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55,GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 mpirun --bind-to core -np 2 /home/hby/a100-dual-20261209/cuda-build/scaling-driver/mfem_weekly scaling cuda 32 4 lor-amg 5
```
