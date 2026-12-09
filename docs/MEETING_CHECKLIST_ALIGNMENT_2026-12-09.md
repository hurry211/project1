# 《李老师组会整改清单》逐项对照与官方算例覆盖总表 (2026-12-09 更新)

本文件对照 2026 年 11 月 27 日组会整改清单的 6 大条目，基于主分支 `main` 当前已合入并验证的全部代码与 A100/本地证据，给出**逐项完成状态、代码入口流程图、MFEM 官方算例覆盖表**，以及**仍需外部配合或后续深化的客观边界**。

---

## 一、第 1 项：完整自主求解工作流图与容错/人工确认清单

```text
用户中英文题目 (Markdown / JSON)
  │  [1. 规格解析与冻结]
  ├─► sciagent/blind_protocol.py (seal) / experiments/mfem_ex1_local/run.py
  │     └─► 缺字段 / 非法区间 / 不支持边界类型 ──► 立即抛出 ValueError 并终止（Fail-Closed）
  ▼
[2. 离散与求解器选型]
  ├─► sciagent/discretization_advisor.py (recommend_configuration)
  │     └─► 输出：空间阶次、装配模式 (PA/FA)、线性/非线性求解器、预条件器及回退策略
  ▼
[3. 几何 / 网格 / C++ 求解执行]
  ├─► CAD/Gmsh/单元剖分: experiments/cad_tmop_a100/ (OpenCASCADE .step + TMOP)
  ├─► 局部/A100 求解: experiments/mfem_ex1_local/select_mesh.py · stage2_multidiscretization_a100 · cfac_1m_a100
  │     └─► Slurm/进程超时或检查点 SHA-256 损坏 ──► sciagent/job_monitor.py 硬拦截停机
  ▼
[4. 五级独立验收闸门（PO12 严格隔离）]
  ├─► Level 1–3: 离散阶次、强形式内点残差、边界通量一致性 (verify_stage2.py / verify_heat.py)
  ├─► Level 4: 无真解 CFAC 上下界 (cfac/batch_checker.py · cfac/mixed_checker.py · cfac/oscillation.py)
  └─► Level 5: 25 节点参数 UQ 区间检验 (sciagent/uq_gate.py)
  ▼
[5. 审批与证据封印]
  └─► sciagent/hitl_gate.py + docs/hitl_dashboard.html ──► DELIVER / ABSTAIN + ACCEPTANCE.json + SHA256SUMS
```

### 可直接复用步骤 vs 仍需人工确认步骤

| 算例类别 | 自动化复用步骤 | 仍需人工 / HITL 确认步骤 |
|---|---|---|
| 二维变系数混合边界扩散 | 规格冻结、边界符号解析、网格收敛序列、`select_mesh.py`、边界通量独立验算 | 目标容差 `τ` 物理合理性、预算不足拒签（`ABSTAIN`）后是否放宽预算 |
| 单位方形 `P1/RT0/RT1` 无真解 CFAC | `batch_check_rt0/rt1`、SA-AMG 流修正、Interval `Jet2` `osc_K` 上界、Poincaré 地板裁决 | 决定触发 `PAIR_SUFFICIENT` 时继续加密还是优先做 `RT1` 升阶 |
| `H(curl)` / `H(div)` / `DG` / 非线性 / 耦合 / CAD+TMOP | `discretization_advisor.py` 白名单配置、CUDA 装配求解、独立 Gauss 积分检验 | 新工程几何 `.step` 导入后的物理组命名与 `TMOP` 质量指标阈值设定 |

---

## 二、第 3 项：MFEM 4.10 官方算例与 MiniApps 覆盖对照表

| 官方算例 / MiniApp | 检验核心能力 | 仓库对应实现与硬件平台 | 已通过关键指标 | 尚未覆盖边界 |
|---|---|---|---|---|
| `ex1` / `ex1p` | `H¹` 标量扩散、部分/全组装、MPI | `mfem_ex1_local/` · `a100_weekly/` (`A100×1/×2`) | 同网格 vs 官方差 `1.452×10⁻⁹`；2 卡强扩展至 `2.15M` DOFs (`1.92×–2.00×`) | 非凸高曲率大形变域无真解 CFAC 尚待拓展 |
| `ex3p` | 3D `H(curl)` `ND` 棱元 + `HypreAMS` | `stage2_multidiscretization_a100/` (**M1**, A100) | `p=1` 阶 `1.9993`，`p=2` 阶 `2.9946`；错系数 `143.93×` 拦截 | 真实多材料高频涡流耦合算例未纳入 |
| `ex4p` | 3D `H(div)` `RT` 面元 + `HypreADS` | `stage2_multidiscretization_a100/` (**M2**, A100) | `p=1` 阶 `0.9976`，`p=2` 阶 `1.9986`；错散度项 `50.21×` 拦截 | 混合压力-速度 Darcy-Stokes 暂未单独验证 |
| `ex6` / `ex6p` | 非结构网格 + 局部 `AMR` | `verifier/amr.py` · `A100_POISSON_AMR` | CPU/A100 同序列标记独立复核通过；悬挂节点 `$C^T K C$` 验证 | 动态各向异性多目标自适应尚在研究中 |
| `ex14p` | 2D `L²` 间断 Galerkin (`DG / SIPG`) | `stage2_multidiscretization_a100/` (**M3**, A100) | `p=1` 阶 `1.9992`，`p=2` 阶 `2.9905`；错变系数 `42,153×` 拦截 | 双曲守恒律迎风限制器未纳入 |
| `ex16` / 热传导 | 时变扩散方程 Crank–Nicolson | `experiments/heat_a100/` (**E3**, A100) | `Q1=1.9999`、`Q2=2.9992`、`CN=1.99999`；错 `κ` 拦截 (`280,309×`)；位级断点续算 `0.0` 差 | 非线性相变热传导未验证 |
| `ex19` 类非线性 | `Newton–Krylov` + 精确切线 | `stage2_multidiscretization_a100/` (**M4**, A100) | `p=1` 阶 `2.0000`，`p=2` 阶 `2.9999`；漏非线性项 `54,150×` 拦截 | 分岔与强非单调本构未覆盖 |
| 块算子 / 热-流耦合 | `BlockOperator` (`Q2–Q1` Stokes + `Q2` 耗散传热) | `stage2_multidiscretization_a100/` (**M5**) · `thermal_fluid_a100/` (A100) | 速度/温度 `Q2` 阶 `2.99/2.98`、CN 阶 `2.02/2.01`、动能耗散守恒 `8.1×10⁻⁶`、Kolmogorov 尺度 `4.5×10⁻⁸`；断耗散/错黏度负例 `16,220× / 62,872×` 拦截 | 湍流高雷诺数 RANS/LES 实测数据留待后续 |
| Mesh Explorer / `TMOP` | OpenCASCADE `.step` + 高阶网格优化 | `experiments/cad_tmop_a100/` (A100) | 变形能量降 `3.57×`，$\mu_2$ 降 `2.61×`，边界漂移 `0`，`Q2` 阶 `2.89` | 复杂装配体多体接触网格尚待接入 |

---

## 三、整改清单 6 大条目的当前总核查与剩余待办

| 清单条目 | 12 月 9 日最新 `main` 状态 | 仍存在的问题 / 外部依赖 |
|---|---|---|
| **1. 自主求解流程** | **已完成**（含中文入口、规则选型、CAD+TMOP、断点、5 级检验与本文工作流图） | 无阻塞代码缺口 |
| **2. 分开验收“解原题”与“解得够准”** | **已完成**（`Ex1`、`M1–M5` 5/5 负例、`E3` 错 `κ`、双盲套题零假接受） | 无阻塞代码缺口 |
| **3. 官方对照与盲测推广** | **官方对照已补齐上表；三套文献盲测已归档 `0` 假接受** | **外部配合待办**：需请老师或第三方用 `EXAMINER_QUICKSTART_李老师现场盲测指南.md` 现场出一道未知题目完成第三方真盲测 |
| **4. 无真解容差与 CFAC 边界** | **大幅超额完成**：101k 检验由 `63.26s` 降至 `0.60s`，推至 **104.6 万 DOFs**（双 A100）；混合 D/N (`16/16`)、`verify_l2`、`PO3 osc_K` 与 `864` 次 `H3` 实证闭环 | 复杂三维非结构曲面域与高阶 `$P_k$` 无真解 CFAC 属于后续论文拓展方向（`PO4–PO6`） |
| **5. 配置选型与净收益测算** | **已完成**：`E1` 同卡零干扰 ABBA 交叉点、`E2` 2.15M 强扩展、`GPU_AWARE_MPI=ON` (`1.21×–2.22×`)、`discretization_advisor.py` | `n=1024` 时 Python SA-AMG 建网耗时 `61.3 s`（求解仅 `2.05 s`），后续可迁入 C++/CUDA `HYPRE` 压缩至 `2 s` 内 |
| **6. 时变与耦合 + 物理验证** | **已完成闭环**：除 `E3` 时变与 `M5` 块耦合外，已在 A100 补齐**瞬态 `Q2–Q1` Taylor–Green 流体与黏性耗散耦合传热**算例（[热-流报告](THERMAL_FLUID_DISSIPATION_2026-12-09.md)）：`Q2` 阶 `2.99/2.98`、CN 时间阶 `2.02/2.01`、动能耗散守恒误差 `8.14×10⁻⁶`、Kolmogorov 尺度精度 `4.52×10⁻⁸`、关停耗散与错黏度负例 `16,220× / 62,872×` 硬拦截 | **仅余外部高雷诺数湍流/实验对照拓展方向**，清单一至六项工程自建闭环已全部打通 |
