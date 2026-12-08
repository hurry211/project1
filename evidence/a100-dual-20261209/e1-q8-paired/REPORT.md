# E1 — Q8 paired experiment

Compare sine and localized loads on the same A100. Six pairs in the prescribed ABBA order.
12³ hexahedra, Q8, 912,673 DOFs, FP64, one rank, zero initial iterates, original PCG.
Each raw log records the exact invocation and the idle gate. GPU process samples are in gpu-A.log.

## First RHS where LOR-AMG leads p-MG

| Load | Pair | Setup + PCG | Including residual checks |
| --- | --- | ---: | ---: |
| sine | 1 | 10 | 12 |
| sine | 2 | 10 | 10 |
| sine | 3 | 9 | 11 |
| sine | 4 | 10 | 10 |
| sine | 5 | 10 | 10 |
| sine | 6 | 10 | 11 |
| localized | 1 | 10 | 10 |
| localized | 2 | 10 | 11 |
| localized | 3 | 10 | 10 |
| localized | 4 | 10 | 10 |
| localized | 5 | 9 | 10 |
| localized | 6 | 11 | 12 |
| sine | Median | 10.0 | 10.5 |
| localized | Median | 10.0 | 10.0 |

None means no crossover in 12 RHS. Medians treat those pairs as right-censored.

## Costs through 12 RHS

| Load | Pair | Method | Shared prep (s) | Preconditioner setup (s) | PCG (s) | Residual check and surrounding overhead (s) | Discarded pilots (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| sine | 1 | jacobi | 114.669 | 0.0920718 | 44.0803 | 1.50159 | — |
| sine | 1 | lor-amg | 114.669 | 10.7182 | 11.2067 | 2.09491 | 12.1815 |
| sine | 1 | p-mg | 114.669 | 0.614712 | 23.8968 | 0.296895 | — |
| localized | 1 | jacobi | 110.677 | 0.0957867 | 165.422 | 1.46215 | — |
| localized | 1 | lor-amg | 110.677 | 10.3349 | 11.2294 | 1.20591 | 29.9805 |
| localized | 1 | p-mg | 110.677 | 0.60669 | 23.9141 | 0.491425 | — |
| localized | 2 | jacobi | 111.605 | 0.0950282 | 167.334 | 0.626381 | — |
| localized | 2 | lor-amg | 111.605 | 10.5615 | 11.1502 | 1.79557 | 30.1309 |
| localized | 2 | p-mg | 111.605 | 0.645493 | 24.1702 | 0.589555 | — |
| sine | 2 | jacobi | 114.235 | 0.0955068 | 43.99 | 1.46258 | — |
| sine | 2 | lor-amg | 114.235 | 10.6798 | 11.1967 | 1.69808 | 12.071 |
| sine | 2 | p-mg | 114.235 | 0.626118 | 24.1752 | 0.61837 | — |
| localized | 3 | jacobi | 109.485 | 0.0945312 | 169.915 | 1.25776 | — |
| localized | 3 | lor-amg | 109.485 | 10.6908 | 11.3116 | 1.03114 | 30.6773 |
| localized | 3 | p-mg | 109.485 | 0.5626 | 24.3304 | 1.13112 | — |
| sine | 3 | jacobi | 113.609 | 0.0945292 | 43.9882 | 1.54472 | — |
| sine | 3 | lor-amg | 113.609 | 10.5583 | 11.203 | 2.08215 | 12.1448 |
| sine | 3 | p-mg | 113.609 | 0.638811 | 24.3537 | 0.426911 | — |
| sine | 4 | jacobi | 114.801 | 0.0967655 | 43.5257 | 1.23455 | — |
| sine | 4 | lor-amg | 114.801 | 10.574 | 11.0985 | 0.964193 | 12.0666 |
| sine | 4 | p-mg | 114.801 | 0.635082 | 23.9059 | 0.378829 | — |
| localized | 4 | jacobi | 111.17 | 0.0922015 | 167.323 | 1.08814 | — |
| localized | 4 | lor-amg | 111.17 | 10.2275 | 11.1404 | 1.48902 | 30.2455 |
| localized | 4 | p-mg | 111.17 | 0.623328 | 23.8335 | 0.914445 | — |
| sine | 5 | jacobi | 115.33 | 0.289115 | 43.8286 | 2.20463 | — |
| sine | 5 | lor-amg | 115.33 | 10.657 | 11.1404 | 1.00944 | 12.4041 |
| sine | 5 | p-mg | 115.33 | 0.627296 | 24.0707 | 0.658618 | — |
| localized | 5 | jacobi | 112.389 | 0.0981107 | 167.555 | 1.42534 | — |
| localized | 5 | lor-amg | 112.389 | 10.2078 | 11.1598 | 1.02079 | 30.0876 |
| localized | 5 | p-mg | 112.389 | 0.484136 | 24.183 | 0.595292 | — |
| localized | 6 | jacobi | 112.913 | 0.0944878 | 165.775 | 0.881228 | — |
| localized | 6 | lor-amg | 112.913 | 11.8659 | 11.2819 | 1.48494 | 29.6982 |
| localized | 6 | p-mg | 112.913 | 0.649352 | 23.7533 | 0.324687 | — |
| sine | 6 | jacobi | 114.651 | 0.0925139 | 43.6057 | 1.1973 | — |
| sine | 6 | lor-amg | 114.651 | 10.2634 | 11.1018 | 1.42019 | 12.0138 |
| sine | 6 | p-mg | 114.651 | 0.610203 | 23.9674 | 0.369077 | — |

Passed structural and residual checks. Maximum true relative residual 6.468e-12.
Other-process rows with positive SM utilization: 0.
The residual column includes host work and synchronization surrounding the check.
Pairing controls GPU identity and order. One-second utilization samples may miss brief overlap.
The selection replay reuses the winning pilot and charges the two discarded pilots.

## Captured commands

```bash
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 sine
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 localized
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 localized
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 sine
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 localized
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 sine
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 sine
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 localized
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 sine
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 localized
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 localized
env CUDA_VISIBLE_DEVICES=GPU-7d37ac71-30f0-0bfe-3f9e-91898643da55 OMP_NUM_THREADS=1 /home/hby/a100-dual-20261209/cuda-build/q8-driver/mfem_weekly multirhs cuda 1 sine
```
