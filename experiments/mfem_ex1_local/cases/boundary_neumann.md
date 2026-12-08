# Dirichlet and Neumann

```json
{
  "domain": [
    0,
    1,
    0,
    1
  ],
  "diffusion": "2 + x/4 + y/5",
  "exact_solution": "x**2 + y**2 + x*y + x + y",
  "boundary": {
    "bottom": {
      "type": "neumann"
    },
    "right": {
      "type": "dirichlet"
    },
    "top": {
      "type": "neumann"
    },
    "left": {
      "type": "dirichlet"
    }
  },
  "target_l2": 0.0003,
  "target_boundary_l2": 0.045
}
```
