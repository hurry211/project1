# Perforated rectangle with Neumann hole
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
      "type": "neumann"
    },
    "hole_left": {
      "type": "neumann"
    },
    "hole_bottom": {
      "type": "neumann"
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
  "target_boundary_l2": 0.045
}
```
