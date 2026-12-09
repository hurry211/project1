# A100 时变耦合热-流系统与物理耗散/Kolmogorov 尺度独立验证报告 (2026-12-09)

本实验直接闭合《李老师组会整改清单》第 6 项要求，在 NVIDIA A100 GPU 上使用 MFEM 4.10 CUDA 求解**瞬态不可压缩 Taylor–Green 流体与黏性耗散耦合传热系统**，并由完全脱离 MFEM 的独立 Python 10×10 Gauss–Legendre 积分器完成时空收敛阶、不可压散度守恒、全局动能-黏性耗散守恒、Kolmogorov 微尺度核对以及两条物理故障负例拦截。

---

## 1. 耦合控制方程与物理交换量

在单位方形 $\Omega = (0,1)^2$、时间区间 $[0, 0.5]$ 上（$\nu = 0.05$，$\kappa_T = 0.1$）：

1. **不可压缩流体动量与连续性方程**（Taylor–Hood $Q_2\text{–}Q_1$ + Crank–Nicolson + Cahouet–Chabard Schur 预条件 `MINRES`）：
   $$\partial_t \mathbf{u} - \nu \Delta \mathbf{u} + \nabla p = \mathbf{0}, \qquad \nabla \cdot \mathbf{u} = 0$$
2. **耦合能量/传热方程**（$Q_2$ + Crank–Nicolson `GMRES + BoomerAMG`）：
   $$\partial_t T + \mathbf{u}_h \cdot \nabla T - \kappa_T \Delta T = \Phi(\mathbf{u}_h) + q_{\mathrm{ext}}, \qquad \Phi(\mathbf{u}_h) = 2\nu |\mathbf{D}(\mathbf{u}_h)|^2$$
   其中对流速度 $\mathbf{u}_h$ 与剪切黏性耗散内热源 $\Phi(\mathbf{u}_h)$ 均直接从当前时间步求得的有限元流场 $\mathbf{u}_h$ 现场提取并单向驱动温度方程（无温度→流场浮力反馈，若需双向热浮力耦合可在后续加入 Boussinesq 项）。

---

## 2. A100 实测与独立 Python 物理核验结果

源码：[`experiments/thermal_fluid_a100/`](../experiments/thermal_fluid_a100/) · 证据包：[`evidence/thermal-fluid-20261209/`](../evidence/thermal-fluid-20261209/)

| 验收维度 | 实测指标与独立核验结果 | 判定 |
|---|---|---|
| **空间 $Q_2$ 收敛阶**（$n=8\to 16\to 32\to 64$, `54,148` DOFs） | 速度 $\mathbf{u}_h$: `3.0016 → 3.0000 → 2.9925`<br>温度 $T_h$: `3.0079 → 3.0003 → 2.9572` | **PASS**（≥ 2.8） |
| **时间 Crank–Nicolson 收敛阶**（`n=64`, 同网格 Richardson `16→32→64`） | 速度 $\mathbf{u}_h$: `2.0175 → 2.0705`<br>温度 $T_h$: `2.0173 → 2.0704` | **PASS**（`[1.9, 2.15]`） |
| **不可压缩质量/散度守恒** | $\|\nabla \cdot \mathbf{u}_h\|_{L^2}$ 最细网格 `1.218×10⁻⁴`（二阶收敛） | **PASS** |
| **动能-黏性耗散全局能量守恒** | 最细网格 `nominal_n64_s256` 从归档 `256` 帧时间中点速度场压缩快照（`data/nominal_n64_s256_umid_q2.npz`）由独立 Python 重新积分黏性耗散，$|K(0) - K_h(0.5) - \int_0^{0.5}\varepsilon_{\nu,\text{recomp}}\,dt|$ 相对误差 **`9.75147×10⁻⁸`**；其余 9 组算例的终态场由归档 `*.csv` 独立积分、累计耗散采用 `meta.csv` 记录的求解器数值积分值 `diss_int_num` | **PASS** |
| **Kolmogorov 耗散微尺度 $\eta_K = (\nu^3/\varepsilon_\nu)^{1/4}$** | 计算值 **`0.161461117`** vs 解析真值 `0.161461110`，相对误差 **`4.521×10⁻⁸`** | **PASS** |
| **负例一：关闭耗散耦合项（`no-dissipation`）** | 求解器正常收敛（残差 `1.33×10⁻¹²`），温度 $L^2$ 误差暴涨 **`16,220×`** | **REJECTED（成功拦截）** |
| **负例二：篡改黏度系数（`wrong-nu`: `0.05→0.01`）** | 求解器正常收敛（残差 `1.42×10⁻¹²`），速度 $L^2$ 误差暴涨 **`62,872×`**、耗散能量失衡 | **REJECTED（成功拦截）** |
