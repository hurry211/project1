# L-shaped domain with three boundary laws

```json
{
  "geometry": {
    "type": "l_shape",
    "cutout": "upper_right_quadrant"
  },
  "domain": [
    1,
    3,
    -0.5,
    1.5
  ],
  "diffusion": "2 + x/4 + y/5",
  "exact_solution": "(x - 1)**2 + (y + 0.5)**2 + (x - 1)*(y + 0.5)/3 + (x - 1)/5",
  "boundary": {
    "bottom": {
      "type": "dirichlet"
    },
    "right_lower": {
      "type": "neumann"
    },
    "notch_horizontal": {
      "type": "neumann"
    },
    "notch_vertical": {
      "type": "robin",
      "beta": "0.5+y/5"
    },
    "top_left": {
      "type": "dirichlet"
    },
    "left": {
      "type": "dirichlet"
    }
  },
  "target_l2": 0.0007,
  "target_boundary_l2": 0.13
}
```
