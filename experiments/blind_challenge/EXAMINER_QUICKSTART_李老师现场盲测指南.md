# 老师现场双盲留出题快速测试指南（零泄露三步协议）

本指南对应仓库内建的 `sciagent.blind_protocol` 双盲验证工作流。出题人无需把解析解发给求解智能体：智能体全程只看到公开题干 `problem_public.md`（无真解、无目标阈值以外的任何作弊信息），完成求解并冻结哈希收据后，再由审计脚本开封核验真值误差并记录 `false_acceptance`。

---

## 第一步 · 出题人加密出题（Seal）

复制模板 `experiments/blind_challenge/examiner_template.example.json` 为私人文件（如 `/tmp/teacher_secret_spec.json`），修改：
- `domain`: 矩形区域 `[xmin, xmax, ymin, ymax]`
- `diffusion`: 扩散系数表达式（常数或变系数，如 `"1 + 0.5*x + 0.25*y"`）
- `exact_solution`: 闭式真解表达式（**仅存于私人文件**）
- `boundary_types`: 四边边界条件（支持 `dirichlet`、`neumann`、`robin`，其中 Robin 需填 `"beta"`）
- `target_l2` / `target_boundary_l2`: 场误差与自然边界误差容差

运行密封命令（公开文件不含解析解，带盐 SHA-256 承诺写入 `commitment.json`）：

```powershell
python -m sciagent.blind_protocol seal `
  --spec D:\blind_live\secret_spec.json `
  --public-out D:\blind_live\public\problem_public.md `
  --commitment-out D:\blind_live\public\commitment.json `
  --secret-out D:\blind_live\private\secret_key.json `
  --format chinese
```

> 出题人只把 `D:\blind_live\public\` 交给求解智能体，`private\secret_key.json` 自己保留。

---

## 第二步 · 求解与无真值交付判决（Solve + Certify）

求解器仅依据 `problem_public.md` 进行独立网格选择、自然边界质量校验并保存完整产物流与冻结收据：

```powershell
python experiments/mfem_ex1_local/select_mesh.py `
  --problem D:\blind_live\public\problem_public.md `
  --output D:\blind_live\run `
  --boundary-controls

python -m sciagent.blind_protocol certify `
  --run-dir D:\blind_live\run `
  --commitment D:\blind_live\public\commitment.json `
  --receipt-out D:\blind_live\public\pre_unseal_receipt.json
```

此步骤会在**尚未解密真解**前，以冻结的 `problem_public.md` 为唯一准则，自动完成以下核验并将 `DELIVER` 或 `ABSTAIN_*` 及全套产物哈希（含 `grid-{n}/used.mesh`、`grid-{n}/sol.gf`、`cfac_certificate.json`）锁定进 `pre_unseal_receipt.json`：
- 校对 `results.json` 与 `problem_public.md` 容差一致；
- 独立复核 `cfac_certificate.json` 与 `sol.gf` 一致，计算有理算术 $P_1$ 上界、$Q_1$ 转换误差上界 $\frac{1}{\sqrt{90}\,n}\|\Delta v_{ij}\|_{\ell^2}$ 及总上界 `q1_total_l2_upper`；
- 开封前独立核验 Dirichlet / Neumann / Robin 边界条件与 `target_boundary_l2` 容差；
- 仅当 `q1_total_l2_upper <= target_l2` 且边界检查全部达标时才签发 `DELIVER`，否则保守拒签 `ABSTAIN_*` 并记录原因。

> 口径说明：仓库中基于文献公开算例的跑批（`evidence/frontiers-20261209/blind_suite/`）属于**内部密封流程排演**；仅当收到独立外部出题人现场提供的未知题面并完成三步协议后，对应归档才标注为“第三方盲测”。

---

## 第三步 · 开封盲审与零假接受审计（Unseal + Audit）

出题人输入私有密钥 `secret_key.json`，核对哈希并计算真实 L2 误差与边界误差（若发生假接受即返回退出码 `2`）：

```powershell
python -m sciagent.blind_protocol unseal `
  --run-dir D:\blind_live\run `
  --receipt D:\blind_live\public\pre_unseal_receipt.json `
  --commitment D:\blind_live\public\commitment.json `
  --secret D:\blind_live\private\secret_key.json `
  --audit-out D:\blind_live\audit.json
```

审计结果 `audit.json` 输出清晰结论：
- `VERIFIED_DELIVERY`: 交付且真值严格达标
- `VERIFIED_ABSTENTION`: 预算不足时保守拒签，成功避险
- `FALSE_ACCEPTANCE_FAILURE`: 任何误交付触发硬拦截（期望始终 `false_acceptance = false`）
