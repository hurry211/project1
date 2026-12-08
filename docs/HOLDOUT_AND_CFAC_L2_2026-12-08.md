# 中文题目入口、留出参考解复核、CFAC 绝对 L² 认证与 Q8 选型回放（2026-12-08）

本轮围绕第一次组会提出的“**先核验程序忠实实现原题，再独立核验数值解达到声明精度**”双层验收要求，归档四部分代码与可离线重验的实验证据。

## 1. 中文题目入口与留出参考解复核

[`experiments/mfem_ex1_local/`](../experiments/mfem_ex1_local/README.md) 提供 Windows（MSYS2 UCRT64 MFEM 4.10）上的 Example 1 官方同网格对照、二维变系数混合边界（Dirichlet / Neumann / Robin）、非矩形与曲边域（L 形域、圆盘、带圆孔矩形）、AMR 以及留出参考解冻结复核流程：

- **Example 1 官方同网格与错边界对照**：单位正方形 `−Δu = 1`、四边零 Dirichlet，`128×128` 网格与官方 `ex1.cpp` 同网格部分装配的最大逐顶点差为 **`1.452×10⁻⁹`**；把上边界误写为 `0.125` 后，四层网格 CG 均收敛且内点残差达标，独立验收器回查冻结原题后全部拒绝。[对照摘要](../evidence/holdout-20261208/mfem-ex1-demo/demo-summary.md) · [现场对照板](../evidence/holdout-20261208/mfem-ex1-demo/demo-board.png)
- **固定中文标签与 JSON 双入口留出复核**：同一变系数混合边界题（底/左 Dirichlet，右 Neumann，上 Robin `beta = 1 + 0.5*x`）分别从[中文题目](../experiments/mfem_ex1_local/cases/holdout_variable_mixed.txt)和 [Markdown JSON](../experiments/mfem_ex1_local/cases/holdout_variable_mixed.md) 输入。求解前先对[留出参考表达式](../experiments/mfem_ex1_local/cases/holdout_variable_mixed.reference.txt)计算 SHA-256 承诺，求解器仅凭显式源项与边界数据按相邻网格差选出 `64×64` 网格（4,225 DOFs，两入口五层解场哈希一致）并生成冻结收据，显式标注 `accuracy_evidence: grid_difference_estimate_only`。开封参考解后独立复核：
  - 相邻网格 `L²` 估计：**`7.8144×10⁻⁵`**
  - 开封后真实 `L²` 误差：**`1.0060×10⁻⁴` ≤ `5×10⁻⁴`**（`reference_passed`）
  - 自然边强残差：右边 `0.07885`、上边 `0.04707`（均 ≤ `0.10`）
  - 5 类收敛负例全部被独立验收拦截：通量反号（`neumann`）、外法向反转（`neumann`）、边界类型误写（`dirichlet`）、Robin 系数错误（`robin`）、Robin 符号错误（`robin`）。
  - 证据归档：[中文入口冻结收据](../evidence/holdout-20261208/holdout-text-20261208.freeze.json) · [中文入口参考复核](../evidence/holdout-20261208/holdout-text-20261208.reference.json) · [JSON 入口参考复核](../evidence/holdout-20261208/holdout-mixed-20261208.reference.json)
- **收紧容差揭示相邻网格差低估真误差**：将同一题的场误差目标收紧至 **`9×10⁻⁵`**（[收紧容差题目](../experiments/mfem_ex1_local/cases/holdout_tight_variable_mixed.txt)），相邻网格差估计（`7.8144×10⁻⁵`）仍选中 `64×64` 网格，但独立开封参考解复核测得真实误差 `1.0060×10⁻⁴ > 9×10⁻⁵`，判定 **`reference_rejected`**。该对照证明“选网格估计”与“连续真误差交付验收”必须分离记账。[收紧容差冻结收据](../evidence/holdout-20261208/holdout-tight-20261208.freeze.json) · [收紧容差拒绝裁决](../evidence/holdout-20261208/holdout-tight-20261208.reference.json)

## 2. CFAC 单位方形齐次 Dirichlet 绝对 `L²` 容差认证

在 [`cfac/rt1_checker.py`](../cfac/rt1_checker.py) 中新增 `L2Certificate` 与 `RT1Checker.verify_l2`：

- **数学条件与有理数比较**：在现有证明适用的单位正方形、齐次 Dirichlet、常扩散系数 `κ > 0` 下，一维区间 Poincaré 不等式在两个坐标方向各贡献至少 `π² ‖u − v‖²_L²`，取有理下界 `π > 3` 得严格有理上界：
  `‖u − v‖²_L² ≤ U_energy² / (18 κ)`。
  检查器直接以精确有理数比较 `upper_sq ≤ tol_L2²`；上界未低于容差时返回 `UNDETERMINED`（不误作否决结论），输入摘要失配或能量证书未通过时返回 `UNVERIFIED`。
- **12 份归档场的离线重验**：[`research/cfac/replay_meeting_l2.py`](../research/cfac/replay_meeting_l2.py) 对常源项与分片源项、CPU 与 A100 共 12 份 RT1 归档场按 `L² ≤ 1/100` 重验，**4 个细网格场通过（`PASS`）、8 个粗网格场未定（`UNDETERMINED`）**；常源项与分片源项细网格 `L²` 上界分别约为 **`0.005182`** 与 **`0.008159`**。[能量认证报告](../evidence/cfac/l2-20261208/REPORT.md) · [`L²` 重验结果](../evidence/cfac/l2-20261208/cfac-l2-replay-20261208.json)

## 3. Q8 多右端项局部载荷对照与选型净成本回放

在 [`benchmarks/a100_weekly/replay_selection_cost.py`](../benchmarks/a100_weekly/replay_selection_cost.py) 中对正弦模态与局部高斯包络两批共 216 次 A100 Q8（912,673 DOFs）求解记录做选型净成本回放，完整计入逐次残差重算与淘汰候选前两次试跑成本（详见 [Q8 多右端项与选型报告](A100_Q8_MULTIRHS_2026-12-06.md#局部载荷对照与短试跑选型净成本回放)）。

## 4. 离线复核命令

无需编译 MFEM，在仓库根目录即可用 Python 离线复核上述全部归档证据与单元测试：

```bash
# 1) CFAC L2 证书单测与 12 份归档重验
python -m pytest --noconftest -q tests/test_cfac_rt1_checker.py tests/test_cfac_checker.py tests/test_cfac_rt1_study.py tests/test_cfac_rt1_controller.py tests/test_holdout_and_q8_replay.py
python -m research.cfac.replay_meeting_l2 evidence/cfac/l2-20261208 --tolerance 1/100 --output runs/cfac-l2-rerun.json

# 2) 留出参考解离线开封复核（需安装 numpy 与 sympy；原门槛通过，收紧门槛返回退出码 2 拒绝）
PYTHONPATH=experiments/mfem_ex1_local python experiments/mfem_ex1_local/check_holdout.py compare \
  evidence/holdout-20261208/holdout-text-20261208 \
  evidence/holdout-20261208/holdout-text-20261208.freeze.json \
  experiments/mfem_ex1_local/cases/holdout_variable_mixed.reference.txt \
  runs/holdout-text-rerun.reference.json

PYTHONPATH=experiments/mfem_ex1_local python experiments/mfem_ex1_local/check_holdout.py compare \
  evidence/holdout-20261208/holdout-tight-20261208 \
  evidence/holdout-20261208/holdout-tight-20261208.freeze.json \
  experiments/mfem_ex1_local/cases/holdout_variable_mixed.reference.txt \
  runs/holdout-tight-rerun.reference.json

# 3) Q8 多右端项选型净成本回放
python -m benchmarks.a100_weekly.replay_selection_cost runs/selection_cost_rerun.json
```
