# Stage-2 Multi-Discretization, Nonlinear & Coupled A100 Verification Report

| Pillar | Finest `p=1` Order | Finest `p=2` Order | Negative Control Error Ratio | Negative Rejected | Status |
| --- | ---: | ---: | ---: | --- | --- |
| `hcurl` | 1.9993 | 2.9946 | 143.93× | True | **DONE** |
| `hdiv` | 0.9976 | 1.9986 | 50.21× | True | **DONE** |
| `dg` | 1.9992 | 2.9905 | 42152.92× | True | **DONE** |
| `nonlinear` | 2.0000 | 2.9999 | 54149.69× | True | **DONE** |
| `coupled` (T / c) | 2.0000 / 1.9999 | 2.9997 / 2.9989 | 6695.98× / 2276.16× | True | **DONE** |

Overall verdict: **DONE**.
