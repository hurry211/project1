# Perforated rectangle with Dirichlet data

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
  "exact_solution": "x**2+y**2+x*y/5+x/4",
  "boundary": {
    "hole_right": {
      "type": "dirichlet"
    },
    "hole_top": {
      "type": "dirichlet"
    },
    "hole_left": {
      "type": "dirichlet"
    },
    "hole_bottom": {
      "type": "dirichlet"
    },
    "outer_right": {
      "type": "dirichlet"
    },
    "outer_top": {
      "type": "dirichlet"
    },
    "outer_left": {
      "type": "dirichlet"
    },
    "outer_bottom": {
      "type": "dirichlet"
    }
  },
  "target_l2": 0.001,
  "target_boundary_l2": 0.1
}
```
