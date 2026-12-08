# Explicit source for the trigonometric diffusion case

```json
{
  "domain": [
    0,
    1,
    0,
    1
  ],
  "diffusion": "2 + sin(pi*x)*cos(pi*y)/2",
  "source": "(4 + sin(pi*x)*cos(pi*y))*pi**2*sin(pi*x)*sin(pi*y) - pi**2*cos(pi*x)**2*cos(pi*y)*sin(pi*y)/2 + pi**2*sin(pi*x)**2*sin(pi*y)*cos(pi*y)/2",
  "dirichlet": {
    "bottom": 0,
    "right": 0,
    "top": 0,
    "left": 0
  },
  "target_l2": 0.0004
}
```
