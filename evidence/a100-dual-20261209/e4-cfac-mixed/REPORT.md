# E4 — Mixed Dirichlet/Neumann CFAC Error Upper Bounds

Exact rational Prager–Synge energy and Friedrichs-derived $L^2$ upper bounds on $(0,1)^2$ across all four mixed-BC regimes (`3D+1N`, `2-adj-D+2-adj-N`, `1D+3N`, `2-opp-D+2-opp-N`).
Equilibrated RT0 fluxes use exact rational spanning-tree projection rooted at $\Gamma_D$ (`volume_defect_sq = 0`).

| Case | $n$ | $C_F^2$ | $C_T^2$ | True $\|u-v_h\|_a$ | Certified $U_E$ | $U_E / E_{\text{true}}$ | True $\|u-v_h\|_{L^2}$ | Certified $U_{L^2}$ | $U_{L^2} / e_{L^2}$ | $L^2 \le 0.01$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `M1_3D_1N` | 4 | `4/45` | `1` | 2.16231e-01 | 3.05658e-01 | 1.414 | 1.57283e-02 | 7.44070e-02 | 4.73 | UNDETERMINED |
| `M1_3D_1N` | 8 | `4/45` | `1` | 1.09307e-01 | 1.46045e-01 | 1.336 | 4.02872e-03 | 3.55519e-02 | 8.82 | UNDETERMINED |
| `M1_3D_1N` | 16 | `4/45` | `1` | 5.48061e-02 | 7.08681e-02 | 1.293 | 1.01350e-03 | 1.72516e-02 | 17.02 | UNDETERMINED |
| `M1_3D_1N` | 32 | `4/45` | `1` | 2.74222e-02 | 3.48088e-02 | 1.269 | 2.53775e-04 | 8.47359e-03 | 33.39 | PASS |
| `M2_2adjD_2adjN` | 4 | `2/9` | `1` | 2.22925e-01 | 4.25611e-01 | 1.909 | 9.61768e-03 | 1.41870e-01 | 14.75 | UNDETERMINED |
| `M2_2adjD_2adjN` | 8 | `2/9` | `1` | 1.12981e-01 | 1.94583e-01 | 1.722 | 2.48293e-03 | 6.48611e-02 | 26.12 | UNDETERMINED |
| `M2_2adjD_2adjN` | 16 | `2/9` | `1` | 5.67024e-02 | 9.10106e-02 | 1.605 | 6.26958e-04 | 3.03369e-02 | 48.39 | UNDETERMINED |
| `M2_2adjD_2adjN` | 32 | `2/9` | `1` | 2.83804e-02 | 4.33940e-02 | 1.529 | 1.57204e-04 | 1.44647e-02 | 92.01 | UNDETERMINED |
| `M3_1D_3N` | 4 | `4/9` | `19/9` | 1.09443e-01 | 2.08190e-01 | 1.902 | 5.78349e-03 | 1.24140e-01 | 21.46 | UNDETERMINED |
| `M3_1D_3N` | 8 | `4/9` | `19/9` | 5.65752e-02 | 9.23008e-02 | 1.631 | 1.54194e-03 | 5.50376e-02 | 35.69 | UNDETERMINED |
| `M3_1D_3N` | 16 | `4/9` | `19/9` | 2.85828e-02 | 4.22156e-02 | 1.477 | 3.92372e-04 | 2.51725e-02 | 64.15 | UNDETERMINED |
| `M3_1D_3N` | 32 | `4/9` | `19/9` | 1.43364e-02 | 1.98054e-02 | 1.381 | 9.85163e-05 | 1.18097e-02 | 119.88 | UNDETERMINED |
| `M4_2oppD_2oppN` | 4 | `1/9` | `1` | 1.10111e-01 | 1.70815e-01 | 1.551 | 8.94739e-03 | 5.69384e-02 | 6.36 | UNDETERMINED |
| `M4_2oppD_2oppN` | 8 | `1/9` | `1` | 5.53494e-02 | 8.19200e-02 | 1.480 | 2.26394e-03 | 2.73067e-02 | 12.06 | UNDETERMINED |
| `M4_2oppD_2oppN` | 16 | `1/9` | `1` | 2.77138e-02 | 3.99988e-02 | 1.443 | 5.67847e-04 | 1.33329e-02 | 23.48 | UNDETERMINED |
| `M4_2oppD_2oppN` | 32 | `1/9` | `1` | 1.38619e-02 | 1.97392e-02 | 1.424 | 1.42082e-04 | 6.57972e-03 | 46.31 | PASS |

- All 16 energy bounds satisfy $U_E^2 \ge \|u - v_h\|_a^2$ in exact rational arithmetic: `True`.
- All 16 $L^2$ bounds satisfy $U_{L^2}^2 \ge \|u - v_h\|_{L^2}^2$ in exact rational arithmetic: `True`.
- Scope and `UNPROVEN` extensions are documented in `docs/CFAC_MIXED_BOUNDARY_DRAFT.md`.
