# Holdout: variable diffusion with three boundary types

On the unit square, solve `-div(a grad u) = f`. Prescribe the value on the
bottom and left. Prescribe outward flux on the right and flux plus `beta*u`
on the top. The solve receives only the problem data and tolerances.

```json
{
  "domain": [0, 1, 0, 1],
  "diffusion": "2 + x + y/2",
  "source": "-(2 + x + y/2)*(4 + 2*y) - (2*x*(1 + y) + y/2) - (x**2 + 2*y + x/2)/2",
  "boundary": {
    "bottom": {"type": "dirichlet", "value": "x**2 + 1/4"},
    "right": {"type": "neumann", "value": "(3 + y/2)*(2 + 5*y/2)"},
    "top": {"type": "robin", "value": "(5/2 + x)*(x**2 + 2 + x/2) + (1 + x/4)*(2*x**2 + 5/4 + x/2)", "beta": "1 + x/4"},
    "left": {"type": "dirichlet", "value": "y**2 + 1/4"}
  },
  "target_l2": 0.0005,
  "target_boundary_l2": 0.10
}
```
