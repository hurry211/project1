# E3 — Manufactured variable-diffusion heat equation

Verify spatial and temporal accuracy on the unit square through T=0.5.
Q1/Q2 PA with CUDA, PCG+Jacobi at 1e-12, hand-written Crank–Nicolson.
The exact boundary lift xy*t/10 leaves a homogeneous system. The forcing uses endpoint averaging.
Every raw log includes the exact invocation, one record per time step and the MFEM L² error.
The companion CSV exports the mesh cell bounds and nodal field for independent tensor Gauss quadrature.

| Case | MFEM L² | Independent L² | Time-only L² | Rate |
| --- | ---: | ---: | ---: | ---: |
| space-q1-n8 | 0.0047382 | 0.0047382 | — | — |
| space-q1-n16 | 0.00118541 | 0.00118541 | — | 1.9989 |
| space-q1-n32 | 0.00029641 | 0.00029641 | — | 1.9997 |
| space-q1-n64 | 7.41066e-05 | 7.41066e-05 | — | 1.9999 |
| space-q1-n128 | 1.85275e-05 | 1.85275e-05 | — | 1.9999 |
| space-q2-n8 | 0.000148708 | 0.000148708 | — | — |
| space-q2-n16 | 1.86496e-05 | 1.86496e-05 | — | 2.9953 |
| space-q2-n32 | 2.3331e-06 | 2.3331e-06 | — | 2.9988 |
| space-q2-n64 | 2.91704e-07 | 2.91704e-07 | — | 2.9997 |
| space-q2-n128 | 3.64824e-08 | 3.64824e-08 | — | 2.9992 |
| time-dt16 | 4.20325e-06 | 4.20325e-06 | 4.20294e-06 | — |
| time-dt32 | 1.05183e-06 | 1.05183e-06 | 1.05105e-06 | 1.9996 |
| time-dt64 | 2.65451e-07 | 2.65451e-07 | 2.62781e-07 | 1.9999 |
| time-dt128 | 7.52715e-08 | 7.52715e-08 | 6.56966e-08 | 2.0000 |
| time-dt256 | 4.00551e-08 | 4.00551e-08 | 1.64243e-08 | 2.0000 |
| time-reference-dt2048 | 3.64656e-08 | 3.64656e-08 | — | — |
| negative-q2-n64 | 0.0817673 | 0.0817673 | — | — |

Time orders use a same-grid Richardson reference from Δt=1/1024 and Δt=1/2048. The physical L² column retains the spatial error floor.
Space orders use the physical L² error at Δt=1/1024. Acceptance uses the smaller of the two finest adjacent rates.
Negative case independent L² is 2.803e+05× the matched Q2 n=64 control. Rejection at the independent error gate: True.
Maximum allowed boundary error is 1e-12. Maximum allowed relative discrepancy with the MFEM L² is 1e-06.
Overall result: DONE.

## Captured commands

```bash
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 64 2 1024 wrong-constant /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/negative-q2-n64
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 128 1 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q1-n128
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 16 1 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q1-n16
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 32 1 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q1-n32
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 64 1 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q1-n64
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 8 1 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q1-n8
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 128 2 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q2-n128
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 16 2 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q2-n16
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 32 2 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q2-n32
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 64 2 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q2-n64
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 8 2 1024 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/space-q2-n8
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 128 2 128 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/time-dt128
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 128 2 16 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/time-dt16
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 128 2 256 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/time-dt256
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 128 2 32 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/time-dt32
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 128 2 64 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/time-dt64
env CUDA_VISIBLE_DEVICES=GPU-0aa9aee9-9731-1868-1f13-e94971db1e66 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/heat-driver/heat_a100 cuda 128 2 2048 variable /home/hby/a100-dual-20261209/a100-dual-20261209/e3-heat/fields/time-reference-dt2048
```
