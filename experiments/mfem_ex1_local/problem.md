# MFEM Example 1 · Unit-square Poisson

Find a scalar field on the unit square with unit diffusion, unit source and
homogeneous Dirichlet data on all four sides. Use continuous Q1 quadrilaterals
and compare with MFEM Example 1 on the exact same mesh and space. The tolerances
below apply to the discrete verification and official field comparison.

```json
{
  "domain": [0.0, 1.0, 0.0, 1.0],
  "diffusion": 1.0,
  "source": 1.0,
  "dirichlet": {"bottom": 0.0, "right": 0.0, "top": 0.0, "left": 0.0},
  "order": 1,
  "levels": [8, 16, 32],
  "boundary_abs_tol": 1e-12,
  "discrete_residual_rel_tol": 2e-8,
  "official_field_abs_tol": 5e-8
}
```
