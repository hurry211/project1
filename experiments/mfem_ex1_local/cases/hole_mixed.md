# Mixed outer and hole boundary laws

```json
{
  "geometry": {
    "type": "perforated_rectangle",
    "center": [
      0,
      0
    ],
    "radius": 0.35
  },
  "domain": [
    -1,
    1,
    -1,
    1
  ],
  "diffusion": "2+x/5+y/7",
  "exact_solution": "x+0.15*(x**2+y**2)+y/10",
  "boundary": {
    "hole_right": {
      "type": "neumann"
    },
    "hole_top": {
      "type": "robin",
      "beta": "0.45+x/10"
    },
    "hole_left": {
      "type": "dirichlet"
    },
    "hole_bottom": {
      "type": "dirichlet"
    },
    "outer_right": {
      "type": "neumann"
    },
    "outer_top": {
      "type": "robin",
      "beta": "0.45+x/10"
    },
    "outer_left": {
      "type": "dirichlet"
    },
    "outer_bottom": {
      "type": "dirichlet"
    }
  },
  "target_l2": 0.001,
  "target_boundary_l2": 0.045
}
```
