# Curved disk with mixed boundary laws

```json
{
  "geometry": {
    "type": "disk",
    "center": [
      0.25,
      -0.5
    ],
    "radius": 1
  },
  "diffusion": "2 + (x - 0.25)/5 + (y + 0.5)/7",
  "exact_solution": "(x - 0.25)**2 + 2*(y + 0.5)**2 + (x - 0.25)*(y + 0.5)/5 + (x - 0.25)/4",
  "boundary": {
    "northeast": {
      "type": "dirichlet"
    },
    "northwest": {
      "type": "neumann"
    },
    "southwest": {
      "type": "robin",
      "beta": "0.5+(x - 0.25)/10"
    },
    "southeast": {
      "type": "dirichlet"
    }
  },
  "target_l2": 0.001,
  "target_boundary_l2": 0.18
}
```
