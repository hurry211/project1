二维矩形扩散
区域: 0.0, 1.0, 0.0, 1.0
扩散系数: 1
源项: (pi**2*(1 - exp(10*x)) + 100*exp(10*x))*sin(pi*y)/(1 - exp(10))
下边: Dirichlet 0
右边: Neumann -10*exp(10)*sin(pi*y)/(1 - exp(10))
上边: Dirichlet 0
左边: Dirichlet 0
场误差目标: 2e-05
自然边误差目标: 0.0005
