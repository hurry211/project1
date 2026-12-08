# boundary_mixed

```json
{
  "domain": [
    1,
    2,
    -0.5,
    0.5
  ],
  "diffusion": "2 + sin(pi*(x - 1))*cos(pi*y)/4",
  "exact_solution": "x**2 + y**2 + x*y + x + y",
  "boundary": {
    "bottom": {
      "type": "neumann"
    },
    "right": {
      "type": "dirichlet"
    },
    "top": {
      "type": "robin",
      "beta": "0.5 + y**2 + x/10"
    },
    "left": {
      "type": "dirichlet"
    }
  },
  "target_l2": 0.0003,
  "target_boundary_l2": 0.045
}
```
