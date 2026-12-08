# Dirichlet and Robin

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
      "type": "robin",
      "beta": "0.3 + x/5"
    },
    "right": {
      "type": "dirichlet"
    },
    "top": {
      "type": "robin",
      "beta": 0.6
    },
    "left": {
      "type": "dirichlet"
    }
  },
  "target_l2": 0.0003,
  "target_boundary_l2": 0.045
}
```
