# 混合 Dirichlet / Neumann 边界条件下的 CFAC 无真解连续误差上界（E4）

本文档将 CFAC 的精确有理数超圆（Prager–Synge）能量证书与绝对 $L^2$ 容差证书，从原有的“单位正方形 + 四边齐次 Dirichlet”推广至**单位正方形上任意非空 Dirichlet 边集与 Neumann 边集组合**（共 15 种边划分，涵盖 3D+1N、2 邻边 D + 2 邻边 N、2 对边 D + 2 对边 N、1D+3N 以及 4D 退化情形）。凡超出当前严格证明前提的推广均在末节显式标注为 `UNPROVEN`。

---

## 1. 连续问题、函数空间与弱形式

设区域 $\Omega = (0,1)^2$，四条边界边记为：

- `bottom`：$y = 0$，外法向 $n = (0,-1)$；
- `right`：$x = 1$，外法向 $n = (1,0)$；
- `top`：$y = 1$，外法向 $n = (0,1)$；
- `left`：$x = 0$，外法向 $n = (-1,0)$。

将四条边划分为非空本质边界 $\Gamma_D \neq \emptyset$（至少包含一条完整边）与自然边界 $\Gamma_N = \partial\Omega \setminus \overline{\Gamma_D}$。定义原函数空间与能量范数：

$$V := H^1_D(\Omega) = \{w \in H^1(\Omega) : w|_{\Gamma_D} = 0\}, \qquad \|w\|_a^2 := \int_\Omega a |\nabla w|^2 \, dx,$$

其中扩散系数 $a > 0$ 为正有理常数。连续边值问题为：求 $u \in H^1_D(\Omega)$，使得对一切 $w \in H^1_D(\Omega)$，

$$\int_\Omega a \nabla u \cdot \nabla w \, dx = \int_\Omega f \, w \, dx + \int_{\Gamma_N} g_N \, w \, ds,$$

对应强形式 $-\nabla\cdot(a\nabla u) = f$（于 $\Omega$ 内）、$u = 0$（于 $\Gamma_D$ 上）、$a\nabla u \cdot n = g_N$（于 $\Gamma_N$ 上）。

---

## 2. 混合边界下的平衡通量条件与误差恒等式

延续 `cfac` 的通量符号约定：真通量为 $p := a\nabla u$，满足 $\operatorname{div} p = -f$（于 $\Omega$）及 $p \cdot n = g_N$（于 $\Gamma_N$）。

对任意协调候选解 $v \in H^1_D(\Omega)$ 与任意辅助通量 $q \in H(\operatorname{div}; \Omega)$，令误差 $e := u - v \in H^1_D(\Omega)$。由分部积分（利用 $e|_{\Gamma_D} = 0$）：

$$\int_\Omega q \cdot \nabla e \, dx = -\int_\Omega (\operatorname{div} q) \, e \, dx + \int_{\Gamma_N} (q \cdot n) \, e \, ds.$$

与连续弱形式相减，得到混合边界下的**精确误差分解恒等式**：

$$\|u - v\|_a^2 = \int_\Omega (q - a\nabla v)\cdot \nabla e \, dx + \int_\Omega \underbrace{(f + \operatorname{div} q)}_{\delta_\Omega} e \, dx + \int_{\Gamma_N} \underbrace{(g_N - q\cdot n)}_{\delta_N} e \, ds.$$

- **精确体积与 Neumann 平衡情形**（$\delta_\Omega \equiv 0$ 且 $\delta_N|_{\Gamma_N} \equiv 0$）：$\int_\Omega (q - a\nabla u)\cdot\nabla e \, dx = 0$，直接给出混合边界 **Prager–Synge 超圆恒等式**：
  $$G := \|q - a\nabla v\|_{a^{-1}}^2 = \|u - v\|_a^2 + \|q - a\nabla u\|_{a^{-1}}^2 \ge \|u - v\|_a^2.$$
- **一般非精确平衡与载荷振荡情形**：对三项分别应用 Cauchy–Schwarz 不等式，并代入下节严格证明的 Friedrichs 常数 $C_F(\Gamma_D)$ 与迹常数 $C_T(\Gamma_D, \Gamma_N)$：
  $$\|e\|_{L^2(\Omega)} \le \frac{C_F}{\sqrt{a}}\|e\|_a, \qquad \|e\|_{L^2(\Gamma_N)} \le \frac{C_T}{\sqrt{a}}\|e\|_a,$$
  当 $\|e\|_a > 0$ 时约去 $\|e\|_a$（$\|e\|_a = 0$ 时平凡成立），得到：
  $$\|u - v\|_a \le \sqrt{G} + \sqrt{c_\Omega} + \sqrt{c_N}, \qquad c_\Omega := \frac{C_F^2}{a}\|\delta_\Omega\|_{L^2(\Omega)}^2, \quad c_N := \frac{C_T^2}{a}\|\delta_N\|_{L^2(\Gamma_N)}^2.$$
  对交叉项采用向上取整有理平方根 $\operatorname{sqrtUp}(\cdot)$ 展开平方，即得严格有理能量误差上界 $U_E^2 \ge \|u - v\|_a^2$；再由同一 Friedrichs 不等式立得**严格有理绝对 $L^2$ 误差上界**：
  $$\|u - v\|_{L^2(\Omega)}^2 \le \frac{C_F^2}{a}\|u - v\|_a^2 \le \frac{C_F^2}{a} U_E^2 =: U_{L^2}^2.$$

---

## 3. Friedrichs 常数 $C_F(\Gamma_D)$ 与 Neumann 迹常数 $C_T(\Gamma_D, \Gamma_N)$ 的严格证明

### 3.1 Friedrichs 常数 $C_F^2 = \frac{4}{9 m_D}$

在一维区间 $(0,1)$ 上，算子 $-z'' = \lambda z$ 的最小特征值由端点条件唯一确定：

1. 两端均为零（$z(0)=z(1)=0$）：$\lambda_1 = \pi^2$；
2. 恰有一端为零（如 $z(0)=0, z'(1)=0$）：$\lambda_1 = (\pi/2)^2 = \pi^2 / 4$；
3. 两端均自由：$\lambda_1 = 0$。

对任意 $w \in C^1(\overline{\Omega}) \cap H^1_D(\Omega)$（由稠密性推广至 $H^1_D(\Omega)$），按 Fubini 定理分别沿 $x$ 与 $y$ 积分，得：

$$\|\nabla w\|_{L^2(\Omega)}^2 = \int_0^1\!\!\int_0^1 |\partial_x w|^2\,dx\,dy + \int_0^1\!\!\int_0^1 |\partial_y w|^2\,dy\,dx \ge \frac{m_x + m_y}{4}\pi^2 \|w\|_{L^2(\Omega)}^2,$$

其中 $m_x \in \{0, 1, 4\}$ 分别对应 `left`/`right` 中有 $0, 1, 2$ 条 Dirichlet 边，$m_y \in \{0, 1, 4\}$ 对应 `bottom`/`top`。令 $m_D := m_x + m_y \in \{1, 2, 4, 5, 8\}$（因 $\Gamma_D \neq \emptyset$，$m_D \ge 1$），取有理下界 $\pi > 3$（即 $\pi^2 > 9$），得严格有理常数：

$$C_F(\Gamma_D)^2 = \frac{4}{9 m_D}.$$

特例校验：当四边全为 Dirichlet 时，$m_D = 8$，$C_F^2 / a = \frac{4}{72 a} = \frac{1}{18 a}$，**与既有 `cfac/checker.py` 和 `cfac/rt1_checker.py` 完全一致**。

### 3.2 Neumann 迹常数 $C_T^2 \in \{0, 1, 19/9\}$

- **情形 1（$\Gamma_N = \emptyset$）**：无自然边，$C_T^2 = 0$。
- **情形 2（每个坐标轴至多一条 Neumann 边，即每条 Neumann 边的对边均属于 $\Gamma_D$）**：
  若 $x=1 \in \Gamma_N$ 且 $x=0 \in \Gamma_D$，由微积分基本定理与 Cauchy–Schwarz：
  $$|w(1,y)|^2 = \left|\int_0^1 \partial_x w(x,y)\,dx\right|^2 \le \int_0^1 |\partial_x w(x,y)|^2\,dx \implies \|w\|_{L^2(\text{right})}^2 \le \|\partial_x w\|_{L^2(\Omega)}^2.$$
  若另一轴上也有一条 Neumann 边（如 `top`，对边 `bottom` $\in \Gamma_D$），同理 $\|w\|_{L^2(\text{top})}^2 \le \|\partial_y w\|_{L^2(\Omega)}^2$。两边相加：
  $$\|w\|_{L^2(\Gamma_N)}^2 \le \|\partial_x w\|_{L^2(\Omega)}^2 + \|\partial_y w\|_{L^2(\Omega)}^2 = 1 \cdot \|\nabla w\|_{L^2(\Omega)}^2 \implies C_T^2 = 1.$$
- **情形 3（同一轴两条对边均为 Neumann，正交轴两条边均为 Dirichlet，即 $m_\perp = 4$）**：
  不妨设 `bottom` ($y=0$) 与 `top` ($y=1$) 均为 Neumann，`left` 与 `right` 均为 Dirichlet（$\|\partial_x w\|^2 \ge \pi^2 \|w\|^2 > 9\|w\|^2$）。利用权函数 $2y - 1 \in [-1, 1]$：
  $$w(x,1)^2 + w(x,0)^2 = \int_0^1 \partial_y\big((2y-1)w(x,y)^2\big)\,dy = 2\int_0^1 w^2\,dy + 2\int_0^1 (2y-1)w\,\partial_y w\,dy.$$
  由 $|2y-1|\le 1$ 及 $2|w\,\partial_y w| \le w^2 + |\partial_y w|^2$，对 $x \in (0,1)$ 积分得：
  $$\|w\|_{L^2(\text{top})}^2 + \|w\|_{L^2(\text{bottom})}^2 \le 3\|w\|_{L^2(\Omega)}^2 + \|\partial_y w\|_{L^2(\Omega)}^2 \le \frac{3}{9}\|\partial_x w\|_{L^2(\Omega)}^2 + \|\partial_y w\|_{L^2(\Omega)}^2 \le \|\nabla w\|_{L^2(\Omega)}^2 \implies C_T^2 = 1.$$
- **情形 4（单边 Dirichlet + 三边 Neumann，即 $m_D = 1, |\Gamma_N| = 3$）**：
  不妨设 `left` ($x=0$) 为唯一 Dirichlet 边（$\|\partial_x w\|^2 > \frac{9}{4}\|w\|^2$），`right`、`bottom`、`top` 为 Neumann。
  - 对边 `right`：$\|w\|_{L^2(\text{right})}^2 \le \|\partial_x w\|_{L^2(\Omega)}^2$；
  - 对平行双边 `top` + `bottom`，在 $(2y-1)$ 恒等式中取 Young 参数 $\beta = 2$（即 $2|(2y-1)w\,\partial_y w| \le \frac{1}{2}w^2 + 2|\partial_y w|^2$）：
    $$\|w\|_{L^2(\text{top})}^2 + \|w\|_{L^2(\text{bottom})}^2 \le \frac{5}{2}\|w\|_{L^2(\Omega)}^2 + 2\|\partial_y w\|_{L^2(\Omega)}^2 \le \frac{5}{2}\cdot\frac{4}{9}\|\partial_x w\|_{L^2(\Omega)}^2 + 2\|\partial_y w\|_{L^2(\Omega)}^2 = \frac{10}{9}\|\partial_x w\|_{L^2(\Omega)}^2 + 2\|\partial_y w\|_{L^2(\Omega)}^2.$$
  - 三边合计：
    $$\|w\|_{L^2(\Gamma_N)}^2 \le \left(1 + \frac{10}{9}\right)\|\partial_x w\|_{L^2(\Omega)}^2 + 2\|\partial_y w\|_{L^2(\Omega)}^2 \le \frac{19}{9}\|\nabla w\|_{L^2(\Omega)}^2 \implies C_T^2 = \frac{19}{9}.$$

| 边界配置类别 | Dirichlet 边数 | Neumann 边数 | $m_D$ | $C_F^2$ | $C_T^2$ |
|---|---:|---:|---:|---|---|
| 全 Dirichlet（退化回原检查器） | 4 | 0 | 8 | `1/18` | `0` |
| 三边 Dirichlet + 单边 Neumann (`M1`) | 3 | 1 | 5 | `4/45` | `1` |
| 对边 Dirichlet + 对边 Neumann (`M4`) | 2 | 2 | 4 | `1/9` | `1` |
| 邻边 Dirichlet + 邻边 Neumann (`M2`) | 2 | 2 | 2 | `2/9` | `1` |
| 单边 Dirichlet + 三边 Neumann (`M3`) | 1 | 3 | 1 | `4/9` | `19/9` |

### 3.3 零均值局部振荡的 Payne–Weinberger 与散度迹收紧

当通量满足精确单元平衡（$\operatorname{div} q_h = -f_h$）且 Neumann 边矩满足 $\int_e q_h\cdot n\,ds = \int_e g_N\,ds$ 时，体积残差 $\delta_\Omega|_K = f - f_{h,K}$ 在每个三角形 $K$ 上均值为零，自然边残差 $\eta_e := g_N - q_h\cdot n|_e$ 在每条边界边 $e \subset \Gamma_N$ 上均值亦为零。若仅使用全局常数 $C_T$，边内一阶振荡 $\|g_N - \bar{g}_{N,e}\|_{L^2(\Gamma_N)} = O(h)$ 与 $\|u - v_h\|_a = O(h)$ 同阶。利用局部零均值性质可将其严格收紧至高阶：

1. **单元零均值振荡**：凸三角形 $K$（直径平方 $h_K^2 = \max_{r<s}|p_r - p_s|^2 \in \mathbb{Q}$）上的 Payne–Weinberger 不等式（取 $\pi > 3$）给出 $\|e - \bar{e}_K\|_{L^2(K)}^2 \le \frac{h_K^2}{9}\|\nabla e\|_{L^2(K)}^2$，从而体积振荡项由 $O(h)$ 降至 $O(h^2)$。
2. **自然边零均值迹振荡**：设边界边 $e \subset \Gamma_N$ 唯一相邻的网格三角形为 $K_e$，对边顶点为 $p_e$。向量场 $\mathbf{r}(x) = x - p_e$ 在 $K_e$ 其余两条边上法向分量为零，在边 $e$ 上法向分量为常数高 $\frac{2|K_e|}{|e|}$，且 $\operatorname{div}\mathbf{r} = 2$。对 $\mathbf{r}(x) z^2$（其中 $z = e - \bar{e}_{K_e}$ 在 $K_e$ 上均值为零）应用散度定理并代入 Payne–Weinberger 界 $\|z\|_{L^2(K_e)} \le \frac{h_{K_e}}{3}\|\nabla e\|_{L^2(K_e)}$：
   $$\frac{2|K_e|}{|e|}\|e - \bar{e}_{K_e}\|_{L^2(e)}^2 = 2\|z\|_{L^2(K_e)}^2 + 2\int_{K_e} z\,(x - p_e)\cdot\nabla e\,dx \le \frac{8}{9}h_{K_e}^2\|\nabla e\|_{L^2(K_e)}^2 \implies \|e - \bar{e}_{K_e}\|_{L^2(e)}^2 \le \frac{4|e|h_{K_e}^2}{9|K_e|}\|\nabla e\|_{L^2(K_e)}^2.$$
   计入角点单元至多相邻两条 Neumann 边的重数 $m(K_e) \in \{1,2\}$，自然边零均值振荡贡献降至 $O(h^{3/2}) \ll O(h)$。检查器对体积项和自然边项分别取“全局正交 $L^2$ 界”与“均值缺陷 + 局部零均值振荡三角不等式界”两者的精确有理最小值，既保持四边全 Dirichlet 下对任意失衡通量的严格优势，又保证混合边界随网格加密渐近收紧。

---

## 4. 精确有理积分与生成树零缺陷平衡重构

- **独立检查器 [`cfac/mixed_checker.py`](../cfac/mixed_checker.py)**：
  1. 体积项 $G = \|q_h - a\nabla v_h\|_{a^{-1}}^2$ 由三角形三边中点公式（2 阶精确）在 `Fraction` 下精确计算；
  2. 多项式源项振荡 $\|f - f_h\|_{L^2(\Omega)}^2$ 由精确有理 Grundmann–Möller 单纯形求积公式计算（单测已对 $a+b \le 9$ 全部单项式 $\xi^a\eta^b$ 与精确阶乘矩 $\frac{a!b!}{(a+b+2)!}$ 逐项比对一致）；
  3. 自然边残差 $\|g_N - q_h\cdot n\|_{L^2(\Gamma_N)}^2$ 在每条 Neumann 边界段上由一维多项式原函数精确有理积分。
- **平衡通量构造 [`research/cfac/mixed_study.py`](../research/cfac/mixed_study.py)**：
  先将每条 Neumann 边法向通量矩精确固定为 $\int_e g_N\,ds$，对内部边与自由 Dirichlet 边求最小二乘初值后，以 $\Gamma_D$ 外部为根在网格对偶图上建立生成树，自叶向根做一次**精确有理数消元修正**，使每个单元严格满足 $\sum_{e\subset\partial K} s_{K,e} F_e = -|K| f_{h,K}$（`volume_defect_sq == 0`），并在保持精确零散度与 Neumann 边矩不变的连续流函数旋度空间（$\psi$ 在 $\Gamma_N$ 各连通分支上取常数）内优化对偶间隙。

### 4.1 四类混合边界制造解 × 四层网格实测结果

在 4 个非平凡高次多项式制造解（均不属于 $P_1$ 原空间，自然边通量 $g_N \not\equiv 0$）与 $n \in \{4, 8, 16, 32\}$ 四层均匀三角网格共 16 组运行上，精确有理检查结果如下（完整数据见归档 `e4-cfac-mixed/results.json`）：

| 算例 | 边界类型 | $C_F^2, C_T^2$ | $n=4$ $U_E/E$ | $n=8$ $U_E/E$ | $n=16$ $U_E/E$ | $n=32$ $U_E/E$ | $n=32$ 真 $L^2$ / 认证上界 $U_{L^2}$ |
|---|---|---|---:|---:|---:|---:|---|
| `M1_3D_1N` | 3D + 1N (`right`) | `4/45`, `1` | 1.414 | 1.336 | 1.293 | **1.269** | `2.538e-4` $\le$ **`8.474e-3`** (`PASS` @ `0.01`) |
| `M2_2adjD_2adjN` | 2 邻边 D + 2 邻边 N | `2/9`, `1` | 1.909 | 1.722 | 1.605 | **1.529** | `1.572e-4` $\le$ **`1.446e-2`** (`UNDETERMINED` @ `0.01`) |
| `M3_1D_3N` | 1D (`left`) + 3N | `4/9`, `19/9` | 1.902 | 1.631 | 1.477 | **1.381** | `9.852e-5` $\le$ **`1.181e-2`** (`UNDETERMINED` @ `0.01`) |
| `M4_2oppD_2oppN` | 2 对边 D + 2 对边 N | `1/9`, `1` | 1.551 | 1.480 | 1.443 | **1.424** | `1.421e-4` $\le$ **`6.580e-3`** (`PASS` @ `0.01`) |

16 组运行（及零通量非平衡负对照）均严格满足 $U_E^2 \ge \|u - v_h\|_a^2$ 与 $U_{L^2}^2 \ge \|u - v_h\|_{L^2}^2$，且能量有效性指标 $U_E / E_{\text{true}}$ 随网格细化单调收敛至 `1.269–1.529`。

---

## 5. 适用范围与尚未证明的边界（`UNPROVEN` 清单）

| 扩展方向 | 当前状态 | 说明与所需前置条件 |
|---|---|---|
| $(0,1)^2$ 上任意 $\Gamma_D \neq \emptyset$ 与 $\Gamma_N$ 边组合、常系数 $a>0$、多项式源项与多项式 $g_N$ | **PROVEN & VERIFIED** | 已在 `cfac/mixed_checker.py` 精确有理实现，并在 `M1–M4` 四类混合边界 × 4 层网格（16 组运行）及零通量缺陷对照上全部通过真误差核验。 |
| 非齐次仿射/多项式 Dirichlet 边界 $u|_{\Gamma_D} = g_D$ | **PROVEN VIA LIFTING（需显式提供协调提升）** | 若先构造精确属于 $P_1(\mathcal{T}_h)$ 的边界提升 $u_D$，令 $\tilde{u} = u - u_D \in H^1_D(\Omega)$，修改源项与 $g_N$ 后可直接套用本证书；一般非多项式 $g_D$ 的迹振荡上界标记为 **`UNPROVEN`**。 |
| Robin 边界条件 $a\nabla u\cdot n + \beta u = g_R$（$\beta > 0$） | **`UNPROVEN`** | 能量范数需改为 $\|w\|_{a,\beta}^2 = \int_\Omega a|\nabla w|^2 + \int_{\Gamma_R} \beta w^2$，超圆恒等式在 $\Gamma_R$ 上耦合了原场迹与通量法向迹 $(q\cdot n + \beta v - g_R)$，尚未在 `cfac/` 中完成有理数证书证明。 |
| 空间变扩散系数 $a(x,y)$ | **`UNPROVEN`** | 需给出积分点之外的全域严格正下界 $0 < a_{\min} \le a(x,y)$，以及非多项式 $1/a(x,y)$ 在计算 $\|q - a\nabla v\|_{a^{-1}}^2$ 时的严格有理区间上界包围。 |
| 非矩形区域（L 形域、曲边圆盘、带圆孔矩形）与纯 Neumann 问题 | **`UNPROVEN`** | 凹角/曲边/多连通域上的 Friedrichs 常数 $C_F(\Omega,\Gamma_D)$ 与迹常数 $C_T(\Omega,\Gamma_D,\Gamma_N)$ 不能沿用 $(0,1)^2$ 分离变量值，必须提供经严格特征值下界认证的区域常数；纯 Neumann 需零均值子空间 Poincaré 常数 $1/\pi$ 及严格零均值投影证明。 |
| 非多项式源项 $f$ 与非多项式 $g_N$（如含 $\sin,\exp$） | **`UNPROVEN`** | 需引入经区间算术严格包围的逐单元/逐边泰勒余项上界，不能直接用浮点求积替代。 |
