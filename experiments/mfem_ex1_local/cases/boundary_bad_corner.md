# boundary_bad_corner

```json
{
  "domain": [
    0,
    1,
    0,
    1
  ],
  "diffusion": 1,
  "source": 0,
  "boundary": {
    "bottom": {
      "type": "dirichlet",
      "value": 0
    },
    "right": {
      "type": "neumann",
      "value": 0
    },
    "top": {
      "type": "neumann",
      "value": 0
    },
    "left": {
      "type": "dirichlet",
      "value": 1
    }
  },
  "target_l2": 0.0003,
  "target_boundary_l2": 0.045
}
```
