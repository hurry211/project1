# Blind Challenge Public Specification

```json
{
  "domain": [
    0.0,
    1.0,
    0.0,
    1.0
  ],
  "diffusion": "1",
  "source": "(-(100*x - 37)**2 - (100*y - 61)**2 + 400)*exp(-(100*x - 37)**2/400 - (100*y - 61)**2/400)/4",
  "boundary": {
    "bottom": {
      "type": "dirichlet",
      "value": "exp(-(100*x - 37)**2/400 - 3721/400)"
    },
    "right": {
      "type": "robin",
      "value": "-61*exp(-(100*y - 61)**2/400 - 3969/400)/2",
      "beta": "1"
    },
    "top": {
      "type": "neumann",
      "value": "-39*exp(-(100*x - 37)**2/400 - 1521/400)/2"
    },
    "left": {
      "type": "dirichlet",
      "value": "exp(-(100*y - 61)**2/400 - 1369/400)"
    }
  },
  "target_l2": 0.0025,
  "target_boundary_l2": 0.1
}
```
