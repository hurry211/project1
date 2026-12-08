# 《MFEM 科学计算智能体初步规划》进度对照与第二阶段多离散/耦合补齐报告（2026-12-09）

本文对照 `MFEM科学计算智能体初步规划.md`（11 月 18 日初版规划）以及官方 MFEM 4.10 示例与 `miniapps`（`ex0`–`ex42`），逐项盘点从第一次组会（11 月 27 日）到本轮双 A100 实测（12 月 8–9 日）的真实进展、本轮新补齐的五大算例闭环（M1–M5）与规则库，以及后续仍待攻克的工程缺口。

---

## 1. 规划五阶段总览对照：进度是否明显推进？

| 规划阶段与核心能力 | 11 月 27 日首会状态 | 12 月 9 日当前状态（含本轮 E1–E4 与 M1–M5） | 进度判定 |
|---|---|---|---|
| **第一阶段：单类方程最小闭环**（问题描述→网格→代码→求解→验证） | 仅固定矩形 `H¹` 标量 Poisson；尚未做官方 `ex1` 对照与错边界负例。 | 已打通 `ex1` 官方同网格对照（差 `1.45e-9`）、错边界 `0.125` 拦截、变系数 + Dirichlet/Neumann/Robin 混合边界、L 形/圆盘/带圆孔曲边域、局部 AMR、中文题目入口 + SHA-256 留出参考解冻结/开封（含收紧容差 `9e-5` 拦截）。 | **显著进步（核心闭环已完备）** |
| **第二阶段：多离散空间、非线性与瞬态**（`H(curl)`、`H(div)`、`DG`、非线性、瞬态、规则库） | 仅独立跑过简单热/波/弹性；`H(curl)`、`H(div)`、`DG`、非线性与结构化规则库均为空白。 | **本轮全面补齐并在 A100 实测验证**：`E3` 时变变系数热方程 Crank–Nicolson（Q1/Q2/CN 阶 `1.9999 / 2.9992 / 2.0000` + 错系数负例 `280,309×`）；**M1** `H(curl)+HypreAMS`（`ex3p`）；**M2** `H(div)+HypreADS`（`ex4p`）；**M3** `DG/SIPG`（`ex14p`）；**M4** 非线性扩散 `Newton–Krylov`；以及结构化规则引擎 `sciagent/discretization_advisor.py`。 | **重大跨越（已覆盖规划第二阶段核心清单）** |
| **第三阶段：并行与高性能加速**（MPI、CUDA、多卡强扩展、预条件选型） | 仅有单机 CPU/Intel Arc 审计与 4-rank CPU MPI；无 A100 实测。 | 单卡 A100 Q2/Q4/Q8 与 AMR 实测；**E1** 专用空闲 A100 上 6 对 ABBA Q8 选型复测（消除并发负载混杂，交叉点同为第 10 项）；**E2** 单卡 vs 双 A100 MPI+CUDA 强扩展至 214.7 万 DOFs（端到端 `1.92×–2.00×`，Jacobi 纯求解 `1.36×–1.64×`）。仍缺 Slurm 调度、检查点恢复与 `GPU_AWARE_MPI=ON` 重建。 | **大幅进步（GPU 实测闭环完成，缺作业调度/检查点）** |
| **第四阶段：可信验证与无真解证书**（五级验证闸门、CFAC） | CFAC 仅支持单位方形全齐次 Dirichlet 能量上界，无绝对 `L²` 与混合边界。 | 新增 CFAC 精确有理绝对 `L²` 认证（`RT1Checker.verify_l2`）与 **E4** 混合 Dirichlet/Neumann 精确有理上界（覆盖全部 15 种边划分，16/16 严格覆盖真误差，有效性 `1.269–1.529`，显式标明 `UNPROVEN` 边界）。仍缺第四/五级物理守恒与参数不确定度量化（UQ）。 | **实质突破（扩展至混合边界与 `L²`）** |
| **第五阶段：多物理场耦合与复杂工程示范** | 仅独立热/波/弹性，无真正双向耦合；无 CAD/STEP。 | **M5** 首次打通真正的**非对称双场强耦合块系统**（`BlockOperator` + `BlockDiagonalPreconditioner(AMG)` + `GMRES`，两场 Q1/Q2 阶 `2.00 / 3.00` + 断耦负例 `6,696× / 2,276×` 拦截）。仍缺 OpenCASCADE/STEP 复杂 CAD、TMOP 网格优化、流体/热-流耦合与人在回路审批 UI。 | **破冰起步（已打通双场强耦合原型，距复杂 CAD/工程示范尚有距离）** |

---

## 2. 本轮新增五大 A100 实测支柱（M1–M5，41 组运行全部 `DONE`）

源码位于 [`experiments/stage2_multidiscretization_a100/`](../experiments/stage2_multidiscretization_a100/)，在专用空闲 A100（`GPU 0`）上运行 CUDA 后端 MFEM 4.10 + HYPRE 2.32.0，由不调用 MFEM 的独立 Python 高斯求积验证器 [`verify_stage2.py`](../experiments/stage2_multidiscretization_a100/verify_stage2.py) 逐一核验（[完整裁决](../evidence/stage2-multidiscretization-20261209/verdicts.json) · [检验报告](../evidence/stage2-multidiscretization-20261209/REPORT.md)）：

| 编号与支柱 | 对应官方示例 | 有限元空间与求解器 | `p=1` 最细收敛阶 | `p=2` 最细收敛阶 | 故障负例（求解器仍收敛） | 独立误差放大倍数与拦截 |
|---|---|---|---:|---:|---|---:|
| <a id="m1"></a>**M1 `H(curl)` 电磁场** | `ex3p` | 3D `ND_FECollection` + `HypreAMS` + PCG | `1.9993` | `2.9946` | 错质量系数 $\kappa^2: 1.5 \to 0.1$ | **`143.93×`**（拒绝） |
| <a id="m2"></a>**M2 `H(div)` 守恒通量** | `ex4p` | 3D `RT_FECollection` + `HypreADS` + PCG | `0.9976` | `1.9986` | 错散度系数 $\alpha: 1.2 \to 0.1$ | **`50.21×`**（拒绝） |
| <a id="m3"></a>**M3 `DG` 不连续 Galerkin** | `ex14p` | 2D `DG_FECollection` (SIPG) + `BoomerAMG` + PCG | `1.9992` | `2.9905` | 变系数误写为常数 $1$ | **`42,152.92×`**（拒绝） |
| <a id="m4"></a>**M4 非线性扩散 PDE** | `ex19` 类非线性 | 2D `H1` + 精确切线 Jacobian `Newton–Krylov` (`GMRES+AMG`) | `2.0000` | `2.9999` | 漏掉非线性项 $\gamma: 2 \to 0$ | **`54,149.69×`**（拒绝） |
| <a id="m5"></a>**M5 双场非对称强耦合** | 块系统 `miniapps` | 2D `BlockOperator` + 块对角 AMG + `GMRES(50)` | `2.0000 / 1.9999` | `2.9997 / 2.9989` | 切断双场耦合项 | **`6,695.98× / 2,276.16×`**（拒绝） |

---

## 3. 离散与求解器规则引擎

[`sciagent/discretization_advisor.py`](../sciagent/discretization_advisor.py) 按规划第 2.4–2.5 节实现了结构化算子特征到求解方案的确定性映射，输出**有限元空间、装配模式、非线性/线性求解器、预条件器、数学理由、适用条件、备选方案、回退策略与实测证据索引**，并将 **E1（Q8 重复求解 ≥ 10 次切 `LOR-AMG`，否则 `p-MG`）** 与 **E2（`GPU_AWARE_MPI=OFF` 双卡避免 `LOR-AMG`、优先部分装配 Jacobi）** 写入规则库（单测见 [`tests/test_discretization_advisor.py`](../tests/test_discretization_advisor.py)）。

---

## 4. 下一步仍待补齐的剩余工程项（按优先级）

1. **外部出题盲测（组会 P0）**：由老师/出题方提供未公开参考解的二维/三维混合边界算例，严格执行冻结→求解→开封独立复核。
2. **启用 `GPU_AWARE_MPI=ON` 重测双卡 LOR-AMG**：验证开启 GPUDirect/CUDA-aware MPI 后，E2 中双卡 LOR-AMG 纯求解效率能否从 `0.53×–0.68×` 扭转为正加速。
3. **复杂 CAD 与网格质量闸门**：接入 OpenCASCADE/STEP 几何导入、Gmsh 命名边界自动校验、Jacobian/扭曲度检查与 TMOP 高阶曲边优化。
4. **参数扫描、UQ、检查点恢复与人在回路**：补齐规划第 2.7/2.8 节的 Slurm 作业监控、检查点恢复、参数不确定度量化（第五级验证）与高风险操作人工审批接口。
