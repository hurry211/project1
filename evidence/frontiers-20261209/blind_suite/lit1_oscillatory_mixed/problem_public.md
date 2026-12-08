二维矩形扩散
区域: 0.0, 1.0, 0.0, 1.0
扩散系数: x/2 + y/4 + 1
源项: -x**2/20 - x*y/5 - (2*y - 5*pi**2*sin(pi*x)*cos(pi*y))*(2*x + y + 4)/20 + pi**2*(2*x + y + 4)*sin(pi*x)*cos(pi*y)/4 + pi*sin(pi*x)*sin(pi*y)/4 - pi*cos(pi*x)*cos(pi*y)/2
下边: Dirichlet sin(pi*x)
右边: Neumann (y + 6)*(2*y - 5*pi*cos(pi*y))/20
上边: Robin x**3/10 + 11*x**2/20 - 3*sin(pi*x)/2, beta=3/2
左边: Dirichlet 0
场误差目标: 0.0008
自然边误差目标: 0.1
