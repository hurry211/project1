"""Interactive Verification, 3-Layer Discretization/Solver/Preconditioner Advisor, Multi-QoI UQ & Approval Console."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from sciagent.discretization_advisor import (
    DiscretizationPlan,
    OperatorStructure,
    PreconditionerPlan,
    SolverPlan,
    recommend_strategy,
    validate_pipeline_compatibility,
)
from sciagent.hitl_gate import (
    ActionProposal,
    ApprovalTamperError,
    evaluate_hitl_policy,
    issue_approval_receipt,
    verify_execution_authorization,
)
from sciagent.uq_gate import UQSample, analyze_2d_gauss_legendre_uq


REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTIERS_DIR = REPO_ROOT / "evidence" / "frontiers-20261209"


def _safe_read_json(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def collect_dashboard_payload() -> dict[str, Any]:
    """Assemble live verified evidence snapshots for static export or HTTP API."""
    blind = _safe_read_json(FRONTIERS_DIR / "blind_suite" / "blind_suite_summary.json")
    gpu_aware = _safe_read_json(FRONTIERS_DIR / "gpu_aware_mpi" / "gpu_aware_comparison.json")
    cad_tmop = _safe_read_json(FRONTIERS_DIR / "cad_tmop" / "cad_tmop_summary.json")
    ckpt = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "checkpoint_audit.json")
    uq = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_level5_report.json")
    uq_multi = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_multi_qoi_and_sparse_report.json")
    uq_samples_5 = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_5x5_samples.json")
    uq_samples_3 = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_3x3_samples.json")
    stage2 = _safe_read_json(REPO_ROOT / "evidence" / "stage2-multidiscretization-20261209" / "stage2_summary.json")
    return {
        "blind": blind,
        "gpu_aware": gpu_aware,
        "cad_tmop": cad_tmop,
        "checkpoint": ckpt,
        "uq": uq,
        "uq_multi": uq_multi,
        "uq_samples_5": uq_samples_5,
        "uq_samples_3": uq_samples_3,
        "stage2": stage2,
    }


def render_dashboard_html(payload: dict[str, Any], *, live_backend: bool = False) -> str:
    """Render a standalone Chinese interactive dashboard with 3-layer advisor & upgraded multi-QoI UQ."""
    data_json = json.dumps(payload, ensure_ascii=False)
    mode_badge = "在线实测后端 (127.0.0.1)" if live_backend else "离线交互快照 (可配合 python -m sciagent.hitl_console --serve 启动在线签章)"
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MFEM 可信科学计算智能体 · 五级验证与三层选型控制台</title>
<style>
  :root {{
    --bg: #0b1220; --card: #121c2f; --card2: #18253d; --border: #273856;
    --text: #e6eefb; --muted: #93a6c8; --accent: #38bdf8; --ok: #22c55e;
    --warn: #f59e0b; --err: #ef4444; --mono: ui-monospace, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }}
  header {{ background: linear-gradient(120deg, #0f172a, #172554); border-bottom: 1px solid var(--border); padding: 18px 28px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }}
  header h1 {{ margin: 0; font-size: 20px; font-weight: 600; }}
  .badge {{ font-size: 12px; padding: 4px 10px; border-radius: 999px; background: rgba(56,189,248,0.15); color: var(--accent); border: 1px solid rgba(56,189,248,0.35); }}
  .tabs {{ display: flex; gap: 8px; padding: 14px 28px 0; border-bottom: 1px solid var(--border); background: #0d1626; flex-wrap: wrap; }}
  .tab {{ background: transparent; border: 1px solid transparent; border-bottom: none; color: var(--muted); padding: 10px 16px; border-radius: 8px 8px 0 0; cursor: pointer; font-size: 14px; font-weight: 500; }}
  .tab.active {{ background: var(--card); color: var(--text); border-color: var(--border); }}
  main {{ max-width: 1280px; margin: 0 auto; padding: 22px 24px 48px; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-bottom: 18px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; margin-top: 14px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .card h3 {{ margin: 0 0 8px; font-size: 15px; color: var(--accent); }}
  .kpi {{ font-size: 24px; font-weight: 700; margin: 4px 0; font-family: var(--mono); }}
  .sub {{ font-size: 12px; color: var(--muted); line-height: 1.55; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(255,255,255,0.02); }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .pill.ok {{ background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(34,197,94,0.35); }}
  .pill.warn {{ background: rgba(245,158,11,0.16); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }}
  .pill.err {{ background: rgba(239,68,68,0.16); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }}
  .form-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; }}
  label {{ display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--muted); }}
  input, select, textarea {{ background: #0b1322; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px; }}
  .btn {{ background: #0284c7; color: #fff; border: none; border-radius: 8px; padding: 9px 15px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  .btn:hover {{ background: #0369a1; }}
  .btn.warn {{ background: #b45309; }}
  .btn.danger {{ background: #b91c1c; }}
  pre {{ background: #080e1a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-family: var(--mono); font-size: 12px; overflow-x: auto; line-height: 1.5; }}
  .kv {{ margin: 6px 0; font-size: 13px; line-height: 1.5; }}
  .kv b {{ color: #cbd5e1; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>MFEM 可信科学计算智能体 · 五级验证与三层选型控制台</h1>
    <div class="sub">零泄露盲测协议 · GPU-Aware MPI 并行通信 · OpenCASCADE STEP + TMOP 曲边网格 · 断点续算 + 多指标 UQ + 人工审批</div>
  </div>
  <span class="badge">{mode_badge}</span>
</header>
<div class="tabs">
  <button class="tab active" data-tab="overview">1. 核心验证实测总览</button>
  <button class="tab" data-tab="advisor">2. 离散 · 求解 · 预条件三层规划</button>
  <button class="tab" data-tab="uq">3. 第五级验证：多指标 UQ · CVaR · 稀疏网格</button>
  <button class="tab" data-tab="hitl">4. 人工审批与签名校验</button>
</div>
<main>
  <section id="overview" class="panel active">
    <div class="grid" id="kpi-grid"></div>
    <div class="card" style="margin-bottom:16px">
      <h3>(1) 零泄露盲测协议 (seal / certify / unseal) 正反例排演结果</h3>
      <div id="blind-table"></div>
    </div>
    <div class="card" style="margin-bottom:16px">
      <h3>(2) CUDA-Aware OpenMPI + HYPRE_WITH_GPU_AWARE_MPI=ON 多 GPU 对比</h3>
      <div id="gpuaware-table"></div>
    </div>
    <div class="card" style="margin-bottom:16px">
      <h3>(3) OpenCASCADE STEP 复杂几何 + MFEM CUDA PA TMOP 曲边高阶求解</h3>
      <div id="cad-table"></div>
    </div>
    <div class="card">
      <h3>(4) CUDA 位级断点续算审计</h3>
      <div id="ckpt-box"></div>
    </div>
  </section>

  <section id="advisor" class="panel">
    <div class="card" style="margin-bottom:16px">
      <h3>一、物理算子驱动的三层解耦选型引擎（离散层 → 求解层 → 预条件层）</h3>
      <p class="sub">将原本耦合在一起的推荐拆分为三个正交但受数学约束关联的层级：① 空间/时间离散与算子装配模式（FA/PA/MF）→ ② 非线性/Krylov 子空间求解器与多右端项策略 → ③ 子空间/代数预条件子与跨 GPU 通信策略。</p>
      <div class="form-grid" style="margin-bottom:14px">
        <label>PDE 物理方程族
          <select id="adv-family">
            <option value="poisson">扩散 / Poisson (H1 对称正定)</option>
            <option value="stokes">不可压 Stokes 鞍点系统 (对称不定)</option>
            <option value="maxwell">电磁 Maxwell 旋度方程 (H(curl))</option>
            <option value="darcy">混合 Darcy / Grad-Div 散度方程 (H(div))</option>
            <option value="dg">间断有限元扩散/输运 (L2 SIPG)</option>
            <option value="nonlinear_diffusion">非线性扩散-对流 (Newton 切线非对称)</option>
            <option value="coupled_reaction_diffusion">多物理场非对称块耦合系统</option>
          </select>
        </label>
        <label>空间维度 <select id="adv-dim"><option value="2">2D</option><option value="3" selected>3D</option></select></label>
        <label>多项式阶次 p <input id="adv-p" type="number" value="4" min="1" max="10" /></label>
        <label>系数强间断/高对比度 <select id="adv-contrast"><option value="false" selected>否 (温和条件数)</option><option value="true">是 (高对比度跳变)</option></select></label>
        <label>MPI GPU 进程数 <input id="adv-ranks" type="number" value="2" min="1" max="8" /></label>
        <label>GPU-Aware MPI <select id="adv-ga"><option value="true">开启 (GPU_AWARE_MPI=ON)</option><option value="false">关闭 (OFF)</option></select></label>
        <label>同算子多右端项数 (RHS) <input id="adv-rhs" type="number" value="1" min="1" max="50" /></label>
      </div>
      <button class="btn" onclick="runAdvisor()">生成三层解耦方案</button>
      <div id="adv-cards" class="grid-3"></div>
    </div>

    <div class="card">
      <h3>二、自定义三层自由组合相容性检验器 (`validate_pipeline_compatibility`)</h3>
      <p class="sub">人工或智能体分别修改“装配方式”、“Krylov 求解器”、“预条件子”时，自动拦截违反代数性质（对称正定性、零空间核、无矩阵 CSR 缺失、LBB inf-sup 条件）的非法配对。</p>
      <div class="form-grid" style="margin-bottom:14px">
        <label>算子性质
          <select id="chk-op">
            <option value="spd">H1 对称正定 (SPD)</option>
            <option value="saddle">鞍点对称不定 (Stokes)</option>
            <option value="hcurl">H(curl) 旋度算子 (含梯度零空间)</option>
            <option value="nonsym">非对称算子 (对流扩散 / Newton)</option>
          </select>
        </label>
        <label>第 1 层：空间与装配模式
          <select id="chk-asm">
            <option value="PARTIAL">PARTIAL (张量积部分装配，无 CSR)</option>
            <option value="FULL">FULL (显式稀疏 CSR 装配)</option>
            <option value="SINGLE_H1">等阶单一 H1 空间 (无混合配对)</option>
          </select>
        </label>
        <label>第 2 层：线性 Krylov 求解器
          <select id="chk-krylov">
            <option value="PCG">PCG (共轭梯度)</option>
            <option value="MINRES">MINRES (最小残差)</option>
            <option value="GMRES(50)">GMRES(50)</option>
            <option value="FGMRES(50)">FGMRES(50) (柔性 GMRES)</option>
          </select>
        </label>
        <label>第 3 层：预条件子
          <select id="chk-prec">
            <option value="BOOMER_AMG">HypreBoomerAMG (标量代数多重网格, 需 CSR)</option>
            <option value="LOR_AMG">LOR-AMG (低阶加密网格桥接, 支持 PA)</option>
            <option value="P_MULTIGRID">p-Multigrid + Chebyshev (支持 PA)</option>
            <option value="JACOBI">OperatorJacobiSmoother (支持 PA)</option>
            <option value="AMS_ADS">HypreAMS / HypreADS (辅助空间, 需 CSR)</option>
            <option value="BLOCK_DIAG">BlockDiagonal Schur (对称正定块对角)</option>
            <option value="BLOCK_TRI">BlockTriangular Schur (非对称块三角)</option>
            <option value="VAR_KRYLOV">变步长内迭代预条件 (非定常算子)</option>
          </select>
        </label>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap">
        <button class="btn" onclick="runCompatCheck()">检验三层组合相容性</button>
        <button class="btn warn" onclick="presetBadPA()">典型错配 1：PA 部分装配 + BoomerAMG</button>
        <button class="btn warn" onclick="presetBadMinres()">典型错配 2：鞍点 MINRES + 非对称块三角预条件</button>
        <button class="btn warn" onclick="presetBadCurl()">典型错配 3：H(curl) 电磁 + 标量 BoomerAMG</button>
      </div>
      <div id="chk-out" style="margin-top:12px"></div>
    </div>
  </section>

  <section id="uq" class="panel">
    <div class="card" style="margin-bottom:16px">
      <h3>一、多物理目标量 (Multi-QoI) gPC / Sobol 敏感度与四重总误差预算 + CVaR 尾部风险</h3>
      <p class="sub">基于 GPU 实测的 5×5 (25 次 CUDA Q2 求解, 16,641 DOFs) 与 3×3 对照样本，补齐四重总误差预算（gPC 网格极值 + 梯度 Lipschitz 网格间隙 + 最高阶谱截断余项 + 空间离散误差界），并同时输出 VaR99、CVaR99（期望超额损失）与免分布假设的 Cantelli 越界概率上界。</p>
      <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:14px">
        <label style="flex-direction:row;align-items:center">观测量 QoI:
          <select id="uq-qoi" onchange="onQoiChange()" style="width:230px">
            <option value="energy_compliance" selected>能量柔度 compliance = (f, u)</option>
            <option value="l2_norm">全场范数 ||u||_L2</option>
            <option value="u_center">中心点响应 u(0.5, 0.5)</option>
          </select>
        </label>
        <label style="flex-direction:row;align-items:center">安全上限 ceiling:
          <input id="uq-ceiling" type="number" step="0.002" value="1.30" style="width:110px" />
        </label>
        <button class="btn" onclick="runUQ()">重算 UQ 风险分层</button>
        <button class="btn warn" onclick="setTightUQ()">切换为尾部越界阈值</button>
        <button class="btn" onclick="setRobustUQ()">切换为稳健安全阈值</button>
      </div>
      <div id="uq-summary-box"></div>
    </div>

    <div class="card">
      <h3>二、高维参数扩展优化：Smolyak 稀疏网格配点 + Sobol 各向异性降维</h3>
      <p class="sub">解决高维随机参数下张量积配点数 M^d 指数爆炸问题：2 级精确度（多项式总次数 ≤ 5）在 3D/4D 下将 PDE 求解次数压缩 4.0×–12.8×，并依据总 Sobol 指标 S_Ti 自动冻结不敏感维度。</p>
      <div id="uq-sparse-box"></div>
    </div>
  </section>

  <section id="hitl" class="panel">
    <div class="card">
      <h3>人工审批策略检查与 SHA-256 签名回执</h3>
      <div class="form-grid" style="margin-bottom:12px">
        <label>提案 ID <input id="hitl-id" value="proposal-uq-tail-20261209" /></label>
        <label>物理模型/边界是否改动 <select id="hitl-phys"><option value="false">否</option><option value="true">是 (触发审批)</option></select></label>
        <label>冻结目标误差 target_l2 <input id="hitl-frozen" type="number" step="1e-5" value="0.0005" /></label>
        <label>提议目标误差 proposed_l2 <input id="hitl-proposed" type="number" step="1e-5" value="0.0005" /></label>
        <label>第 5 级 UQ 结论 <select id="hitl-uq"><option value="ESCALATE_HITL" selected>ESCALATE_HITL (超安全上限)</option><option value="CERTIFIED_ROBUST">CERTIFIED_ROBUST</option></select></label>
        <label>审批人签名 <input id="hitl-reviewer" value="Prof. Li Huiyuan / Lead Reviewer" /></label>
        <label>审批决定 <select id="hitl-decision"><option value="APPROVE">APPROVE (批准继续)</option><option value="REJECT">REJECT (拒绝执行)</option></select></label>
        <label>审批理由 <input id="hitl-rationale" value="已复核第5级UQ尾部风险与加密成本，授权带余量交付" /></label>
      </div>
      <div style="display:flex;gap:10px;flex-wrap:wrap">
        <button class="btn" onclick="runHitlSign(false)">1. 策略审计并签发加密回执</button>
        <button class="btn danger" onclick="runHitlSign(true)">2. 模拟签字后暗中篡改容差 (验证防篡改拦截)</button>
      </div>
      <pre id="hitl-out" style="margin-top:12px">等待提交动作提案...</pre>
    </div>
  </section>
</main>
<script>
const SNAPSHOT = {data_json};
document.querySelectorAll('.tab').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('.tab, .panel').forEach(el => el.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById(btn.dataset.tab).classList.add('active');
  }});
}});

function fmt(x, d=4) {{ return (x === null || x === undefined) ? '—' : Number(x).toExponential(d); }}

function renderOverview() {{
  const b = SNAPSHOT.blind, g = SNAPSHOT.gpu_aware, c = SNAPSHOT.cad_tmop, ck = SNAPSHOT.checkpoint, uq = SNAPSHOT.uq;
  const kpis = [
    {{ title: '(1) 零泄露盲测协议', val: b ? (b.all_false_acceptance_zero ? '0% 误交付' : '异常') : '待运行', sub: b ? `${{b.cases.length}} 组基准排演 + ${{Object.keys(b.negative_controls).length}} 项负例全拦截` : '运行 blind_suite' }},
    {{ title: '(2) GPU-Aware MPI', val: g ? (g.all_consistent_dofs_and_l2 ? '1.21×–2.22× 提速' : '待检') : '待运行', sub: g ? '2.15M Q2 LOR-AMG 跨 GPU 求解 5.29s → 2.39s' : 'OpenMPI CUDA + HYPRE' }},
    {{ title: '(3) STEP CAD + TMOP', val: c ? `${{(c.tmop_study_h2.tmop_solver.init_energy / c.tmop_study_h2.tmop_solver.final_energy).toFixed(2)}}× 能量下降` : '待运行', sub: c ? `曲边贴体漂移 = ${{c.tmop_study_h2.tmop_solver.max_bdr_drift}}` : 'OpenCASCADE + CUDA TMOP' }},
    {{ title: '(4) 断点续算 + 多指标 UQ', val: ck ? `||Δu||=${{fmt(ck.bit_exact_diff.l2_diff, 1)}}` : '待运行', sub: '3 类物理 QoI + CVaR99 + Smolyak 稀疏网格' }}
  ];
  document.getElementById('kpi-grid').innerHTML = kpis.map(k =>
    `<div class="card"><div class="sub">${{k.title}}</div><div class="kpi">${{k.val}}</div><div class="sub">${{k.sub}}</div></div>`
  ).join('');

  if (b) {{
    document.getElementById('blind-table').innerHTML = `<table><thead><tr><th>挑战算例</th><th>格式</th><th>开封前决策</th><th>开封审计结论</th><th>Q1 总上界 / 估计</th><th>真实 L2 误差</th><th>冻结容差</th></tr></thead><tbody>` +
      b.cases.map(r => `<tr><td>${{r.challenge_id}}</td><td>${{r.format}}</td><td><span class="pill ${{r.delivery_decision==='DELIVER'?'ok':'warn'}}">${{r.delivery_decision}}</span></td><td>${{r.audit_verdict}}</td><td>${{fmt(r.q1_total_l2_upper ?? r.certified_upper_est,3)}}</td><td>${{fmt(r.true_l2,3)}}</td><td>${{fmt(r.target_l2,2)}}</td></tr>`).join('') + `</tbody></table>`;
  }}
  if (g) {{
    document.getElementById('gpuaware-table').innerHTML = `<p class="sub">${{g.topology_notes}} | 8 MiB 跨卡传输: 直接 ${{g.smoke_dual_sys.direct_ms.toFixed(3)}} ms vs 主机中转 ${{g.smoke_dual_sys.staged_ms.toFixed(3)}} ms</p>` +
      `<table><thead><tr><th>离散与网格</th><th>预条件</th><th>DOFs</th><th>1-GPU (s)</th><th>2-GPU OFF (s)</th><th>2-GPU ON (s)</th><th>ON / OFF 加速比</th></tr></thead><tbody>` +
      g.physical_dual_a100.map(r => `<tr><td>Q${{r.p}} n=${{r.n}}</td><td>${{r.method}}</td><td>${{r.dofs.toLocaleString()}}</td><td>${{r.np1_baseline.medians.reused_s.toFixed(4)}}</td><td>${{r.np2_off.medians.reused_s.toFixed(4)}}</td><td>${{r.np2_on.medians.reused_s.toFixed(4)}}</td><td><b>${{r.speedup_on_vs_off.reused_s.toFixed(3)}}×</b></td></tr>`).join('') + `</tbody></table>`;
  }}
  if (c) {{
    document.getElementById('cad-table').innerHTML = `<p class="sub">精确 CAD 面积 = ${{c.exact_cad_area.toFixed(8)}} | TMOP 能量 ${{c.tmop_study_h2.tmop_solver.init_energy.toFixed(2)}} → ${{c.tmop_study_h2.tmop_solver.final_energy.toFixed(2)}} | 反转网格负例 min_detJ=${{c.inverted_negative_control.min_detJ.toFixed(5)}} 已拦截</p>` +
      `<table><thead><tr><th>网格层级</th><th>单元数</th><th>Q2 DOFs</th><th>面积误差</th><th>独立 L2 误差 (收敛阶)</th><th>独立 H1 半范误差 (收敛阶)</th></tr></thead><tbody>` +
      c.curved_cad_q2_convergence.map(r => `<tr><td>${{r.tag}} (h=${{r.h}})</td><td>${{r.ne}}</td><td>${{r.dofs}}</td><td>${{fmt(r.area_abs_error,2)}}</td><td>${{fmt(r.independent_l2_error,3)}} (${{r.l2_order ? r.l2_order.toFixed(2) : '—'}})</td><td>${{fmt(r.independent_h1_semi_error,3)}} (${{r.h1_order ? r.h1_order.toFixed(2) : '—'}})</td></tr>`).join('') + `</tbody></table>`;
  }}
  if (ck) {{
    document.getElementById('ckpt-box').innerHTML = `<p class="sub">${{ck.pde}}</p>` +
      `<p>连续跑至 T=0.5 误差: <code>${{fmt(ck.continuous_0_to_200.l2_err,4)}}</code> | step=100 检查点重启与连续运行差异: <span class="pill ok">L2 diff = ${{fmt(ck.bit_exact_diff.l2_diff,2)}} / max_abs = ${{fmt(ck.bit_exact_diff.max_abs_diff,2)}}</span> | 篡改检查点 SHA-256 拦截: <span class="pill ok">${{ck.tampered_checkpoint_rejected}}</span></p>`;
  }}
}}

function localRecommend(p) {{
  const fam = p.pde_family;
  let disc, solver, prec, ref;
  const halo = p.mpi_ranks === 1 ? 'SINGLE_RANK' : (p.gpu_aware_mpi ? 'GPU_AWARE_DIRECT' : 'HOST_STAGED_HALO');
  if (fam === 'stokes') {{
    const pu = Math.max(2, p.polynomial_order);
    disc = {{ fe_space: `Taylor-Hood H1^d(p=${{pu}}) × H1(p=${{pu-1}})`, de_rham_family: 'Mixed_Saddle', assembly_mode: 'FULL (BlockOperator CSR)', time_scheme: 'STEADY / Crank-Nicolson', rationale: '满足 LBB inf-sup 稳定条件，消除伪压力振荡模态。' }};
    solver = {{ nonlinear_solver: 'None (线性)', linear_solver: 'MINRES', multi_rhs_policy: p.multi_rhs_horizon>=2?'REUSE_PRECONDITIONER':'SINGLE_SOLVE', rationale: '对称不定鞍点算子采用三项短递推 MINRES，避免 GMRES 重启停滞，严格要求对称正定块预条件。' }};
    prec = {{ preconditioner: 'BlockDiagonal (速度 AMG + 压力 Cahouet-Chabard Schur)', mpi_halo_strategy: halo, rationale: '对称正定块对角 Schur 补保证 MINRES 正交性与网格无关迭代步数。' }};
    ref = 'docs/THERMAL_FLUID_DISSIPATION_2026-12-09.md';
  }} else if (fam === 'maxwell') {{
    disc = {{ fe_space: `ND_FECollection(p=${{p.polynomial_order}}, dim=${{p.dimension}})`, de_rham_family: 'H(curl)', assembly_mode: 'FULL (HypreParMatrix)', time_scheme: 'STEADY', rationale: '切向连续 Nédélec 棱元严格保持 de Rham 旋度复形，消除伪本征模。' }};
    solver = {{ nonlinear_solver: 'None (线性)', linear_solver: 'PCG', multi_rhs_policy: p.multi_rhs_horizon>=2?'REUSE_PRECONDITIONER':'SINGLE_SOLVE', rationale: '正质量项下旋度算子对称正定，采用 PCG。' }};
    prec = {{ preconditioner: 'HypreAMS (辅助空间 Maxwell 预条件)', mpi_halo_strategy: halo, rationale: '标量 AMG 无法衰减巨大梯度零空间，必须通过离散梯度算子投影至辅助 H1 空间。' }};
    ref = 'docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m1';
  }} else if (fam === 'darcy') {{
    disc = {{ fe_space: `RT_FECollection(p=${{Math.max(0,p.polynomial_order-1)}}, dim=${{p.dimension}})`, de_rham_family: 'H(div)', assembly_mode: 'FULL (HypreParMatrix)', time_scheme: 'STEADY', rationale: '法向连续 Raviart-Thomas 面元严格保证单元局部通量与质量守恒。' }};
    solver = {{ nonlinear_solver: 'None (线性)', linear_solver: 'PCG', multi_rhs_policy: p.multi_rhs_horizon>=2?'REUSE_PRECONDITIONER':'SINGLE_SOLVE', rationale: '加权 H(div) 内积算子对称正定，采用 PCG。' }};
    prec = {{ preconditioner: 'HypreADS (辅助空间散度预条件)', mpi_halo_strategy: halo, rationale: '利用旋度/梯度辅助子空间消除无散零空间核。' }};
    ref = 'docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m2';
  }} else if (fam === 'dg') {{
    disc = {{ fe_space: `DG_FECollection(p=${{p.polynomial_order}}, GaussLobatto)`, de_rham_family: 'L2_DG', assembly_mode: 'FULL (内部面+边界面 SIPG)', time_scheme: 'STEADY', rationale: '分片间断 L2 空间配合对称内罚 SIPG 捕捉间断层与陡梯度。' }};
    solver = {{ nonlinear_solver: 'None (线性)', linear_solver: 'PCG', multi_rhs_policy: p.multi_rhs_horizon>=2?'REUSE_PRECONDITIONER':'SINGLE_SOLVE', rationale: '罚参数充足时 SIPG 矩阵保持对称正定，采用 PCG。' }};
    prec = {{ preconditioner: 'HypreBoomerAMG', mpi_halo_strategy: halo, rationale: '显式装配的 SIPG 矩阵可直接由代数多重网格实现线性复杂度收敛。' }};
    ref = 'docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m3';
  }} else if (fam === 'nonlinear_diffusion') {{
    disc = {{ fe_space: `H1_FECollection(p=${{p.polynomial_order}}, dim=${{p.dimension}})`, de_rham_family: 'H1', assembly_mode: 'FULL (每步精确切线 Jacobian)', time_scheme: 'STEADY', rationale: '显式切线矩阵装配保障非线性本构导数项的二阶收敛精度。' }};
    solver = {{ nonlinear_solver: 'Newton-Krylov (精确 Jacobian)', linear_solver: 'GMRES(50)', multi_rhs_policy: 'SINGLE_SOLVE', rationale: '非线性对流/扩散切线算子通常非对称，内层必须使用 GMRES(50)。' }};
    prec = {{ preconditioner: 'HypreBoomerAMG', mpi_halo_strategy: halo, rationale: '在切线 CSR 矩阵上构建 AMG 抑制网格加密引起的条件数恶化。' }};
    ref = 'docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m4';
  }} else if (fam === 'coupled_reaction_diffusion') {{
    disc = {{ fe_space: `Block H1_FECollection(p=${{p.polynomial_order}}, fields=2)`, de_rham_family: 'Block_H1', assembly_mode: 'FULL (BlockOperator)', time_scheme: 'STEADY', rationale: '分块 H1 连续空间保持场间耦合通量平衡。' }};
    solver = {{ nonlinear_solver: 'None (线性)', linear_solver: 'GMRES(50)', multi_rhs_policy: p.multi_rhs_horizon>=2?'REUSE_PRECONDITIONER':'SINGLE_SOLVE', rationale: '非对称交叉耦合破坏共轭梯度对称性，采用 GMRES(50)。' }};
    prec = {{ preconditioner: 'BlockDiagonal (对角块 HypreBoomerAMG)', mpi_halo_strategy: halo, rationale: '各物理场对角块独立 AMG 预条件消除网格刚性。' }};
    ref = 'docs/ROADMAP_GAP_AUDIT_AND_STAGE2_2026-12-09.md#m5';
  }} else {{
    disc = {{ fe_space: `H1_FECollection(p=${{p.polynomial_order}}, dim=${{p.dimension}})`, de_rham_family: 'H1', assembly_mode: 'PARTIAL (GPU 张量积部分装配)', time_scheme: 'STEADY', rationale: '部分装配将高阶存储从 O(p^2d) 降至 O(p^d)，算子作用复杂度降至 O(p^(d+1))，避免 GPU 显存爆炸。' }};
    solver = {{ nonlinear_solver: 'None (线性)', linear_solver: 'PCG', multi_rhs_policy: p.multi_rhs_horizon>=2?'REUSE_PRECONDITIONER':'SINGLE_SOLVE', rationale: '对称正定椭圆算子采用三项短递推 PCG。' }};
    if (p.mpi_ranks >= 2) {{
      if (p.gpu_aware_mpi && (p.high_contrast_coeff || p.multi_rhs_horizon >= 10)) {{
        prec = {{ preconditioner: 'LOR-AMG (开启 GPU_AWARE_MPI=ON)', mpi_halo_strategy: 'GPU_AWARE_DIRECT', rationale: '低阶加密网格桥接支持 PA 高阶算子，GPU-Aware MPI 实测加速多 GPU LOR-AMG 求解 1.21×–2.22×。' }};
      }} else {{
        prec = {{ preconditioner: 'OperatorJacobiSmoother (PA 无矩阵对角平滑)', mpi_halo_strategy: 'HOST_STAGED_HALO', rationale: '跨 PCIe 多 GPU 且条件数温和时，无建立开销的 PA Jacobi 比跨卡 AMG 快 10× (2.15M DOFs: 0.22s vs 2.39s)。' }};
      }}
      ref = 'docs/FRONTIERS_CAD_GPUAWARE_UQ_HITL_2026-12-09.md#frontier-2';
    }} else if (p.polynomial_order >= 8) {{
      if (p.multi_rhs_horizon >= 10) {{
        prec = {{ preconditioner: 'LOR-AMG (多右端项层级复用)', mpi_halo_strategy: halo, rationale: 'Q8 成对实测表明当右端项数 ≥ 10 时，LOR-AMG 摊平 ~10.5s 建层开销并反超 p-multigrid。' }};
      }} else {{
        prec = {{ preconditioner: 'p-Multigrid (Chebyshev + Q1 AMG)', mpi_halo_strategy: halo, rationale: 'Q8 右端项数 < 10 时，p-Multigrid (~0.6s 建层) 兼容 PA 且总耗时最低。' }};
      }}
      ref = 'docs/A100_DUAL_EXPERIMENTS_2026-12-09.md#1-e1';
    }} else if (!p.high_contrast_coeff && p.polynomial_order <= 4 && p.multi_rhs_horizon === 1) {{
      prec = {{ preconditioner: 'OperatorJacobiSmoother', mpi_halo_strategy: halo, rationale: '单次中低阶 Q1–Q4 温和系数问题零建层开销，端到端最快。' }};
      ref = 'docs/A100_POISSON_AMR_2026-12-06.md';
    }} else {{
      prec = {{ preconditioner: 'LOR-AMG (低阶加密网格 BoomerAMG)', mpi_halo_strategy: halo, rationale: '通过谱等价低阶加密网格为 PA 高阶算子提供代数多重网格收敛率，兼顾省显存与抗高对比度。' }};
      ref = 'docs/A100_DUAL_EXPERIMENTS_2026-12-09.md';
    }}
  }}
  return {{ discretization_plan: disc, solver_plan: solver, preconditioner_plan: prec, empirical_evidence_ref: ref, compatibility: {{ compatible: true, issues: [] }} }};
}}

async function runAdvisor() {{
  const famRaw = document.getElementById('adv-family').value;
  const payload = {{
    pde_family: famRaw === 'nonlinear_diffusion' ? 'diffusion' : famRaw,
    nonlinear: famRaw === 'nonlinear_diffusion',
    symmetric: !['nonlinear_diffusion', 'coupled_reaction_diffusion'].includes(famRaw),
    positive_definite: famRaw !== 'stokes',
    saddle_point: famRaw === 'stokes',
    coupled_fields: ['stokes', 'coupled_reaction_diffusion'].includes(famRaw) ? 2 : 1,
    high_contrast_coeff: document.getElementById('adv-contrast').value === 'true',
    dimension: parseInt(document.getElementById('adv-dim').value),
    polynomial_order: parseInt(document.getElementById('adv-p').value),
    mpi_ranks: parseInt(document.getElementById('adv-ranks').value),
    gpu_aware_mpi: document.getElementById('adv-ga').value === 'true',
    multi_rhs_horizon: parseInt(document.getElementById('adv-rhs').value)
  }};
  let rec = null;
  try {{
    const res = await fetch('/api/advise', {{ method: 'POST', headers: {{'Content-Type':'application/json'}}, body: JSON.stringify(payload) }});
    if (res.ok) rec = await res.json();
  }} catch {{}}
  if (!rec || !rec.discretization_plan) rec = localRecommend(payload);
  const d = rec.discretization_plan, s = rec.solver_plan, pr = rec.preconditioner_plan;
  document.getElementById('adv-cards').innerHTML = `
    <div class="card" style="background:var(--card2)">
      <h3>① 离散与装配层 (Discretization)</h3>
      <div class="kv"><b>有限元空间：</b><code>${{d.fe_space}}</code></div>
      <div class="kv"><b>外微分族：</b><span class="pill ok">${{d.de_rham_family}}</span></div>
      <div class="kv"><b>算子装配模式：</b><code>${{d.assembly_detail || d.assembly_mode}}</code></div>
      <div class="kv"><b>时间推进：</b>${{d.time_scheme}}</div>
      <div class="sub" style="margin-top:8px">${{d.rationale}}</div>
    </div>
    <div class="card" style="background:var(--card2)">
      <h3>② 求解方式层 (Solver)</h3>
      <div class="kv"><b>外层非线性：</b><code>${{s.nonlinear_solver}}</code></div>
      <div class="kv"><b>内层 Krylov：</b><span class="pill ok">${{s.linear_solver}}</span></div>
      <div class="kv"><b>多右端项策略：</b><code>${{s.multi_rhs_policy}}</code></div>
      <div class="sub" style="margin-top:8px">${{s.rationale}}</div>
    </div>
    <div class="card" style="background:var(--card2)">
      <h3>③ 预条件与并行层 (Preconditioner)</h3>
      <div class="kv"><b>预条件子：</b><code>${{pr.preconditioner}}</code></div>
      <div class="kv"><b>跨卡通信：</b><span class="pill ok">${{pr.mpi_halo_strategy}}</span></div>
      <div class="kv"><b>实证锚点：</b><code>${{rec.empirical_evidence_ref}}</code></div>
      <div class="sub" style="margin-top:8px">${{pr.rationale}}</div>
    </div>`;
}}

function runCompatCheck() {{
  const op = document.getElementById('chk-op').value;
  const asm = document.getElementById('chk-asm').value;
  const ks = document.getElementById('chk-krylov').value;
  const pr = document.getElementById('chk-prec').value;
  const issues = [];
  const needCsr = ['BOOMER_AMG', 'AMS_ADS', 'BLOCK_DIAG', 'BLOCK_TRI'].includes(pr);
  const isSpdPrec = ['BOOMER_AMG', 'LOR_AMG', 'P_MULTIGRID', 'JACOBI', 'AMS_ADS', 'BLOCK_DIAG'].includes(pr);
  if (asm === 'PARTIAL' && needCsr) {{
    issues.push({{ code: 'PA_CSR_MISMATCH', layers: '离散装配层 ↔ 预条件层', msg: '部分装配 (PARTIAL) 不生成显式 CSR 稀疏矩阵，代数预条件子无法读取矩阵元。', fix: '改用 LOR-AMG 低阶加密网格桥接、p-Multigrid 或 Jacobi/Chebyshev；或切换为 FULL 全装配。' }});
  }}
  if (op === 'saddle' && asm === 'SINGLE_H1') {{
    issues.push({{ code: 'SADDLE_POINT_INF_SUP_VIOLATION', layers: '算子 ↔ 离散空间层', msg: '鞍点系统使用等阶单一 H1 空间违反 LBB inf-sup 稳定条件，产生伪压力棋盘格振荡。', fix: '改用 Taylor-Hood Q_p/Q_(p-1) 或 H(div)-L2 稳定混合配对。' }});
  }}
  if (ks === 'PCG' && op !== 'spd' && op !== 'hcurl') {{
    issues.push({{ code: 'PCG_NON_SPD_OPERATOR', layers: '算子 ↔ 求解器层', msg: 'PCG 仅适用于对称正定算子，在对称不定鞍点或非对称系统上会除零或发散。', fix: '对称不定鞍点改用 MINRES；非对称算子改用 GMRES(50)。' }});
  }}
  if (ks === 'MINRES' && op === 'nonsym') {{
    issues.push({{ code: 'MINRES_NONSYMMETRIC_OPERATOR', layers: '算子 ↔ 求解器层', msg: 'MINRES 三项递推依赖算子对称性，非对称系统上失去正交极小化性质。', fix: '改用 GMRES(50) 或 FGMRES(50)。' }});
  }}
  if ((ks === 'PCG' || ks === 'MINRES') && !isSpdPrec) {{
    issues.push({{ code: 'KRYLOV_NON_SPD_PRECONDITIONER', layers: '求解器层 ↔ 预条件层', msg: `${{ks}} 严格要求对称正定预条件子，当前所选非对称/变算子预条件会破坏预条件内积。`, fix: '改用对称正定块对角预条件 (BlockDiagonal Schur)，或将求解器换为 GMRES/FGMRES。' }});
  }}
  if (pr === 'VAR_KRYLOV' && ks !== 'FGMRES(50)') {{
    issues.push({{ code: 'VARIABLE_PREC_REQUIRES_FGMRES', layers: '求解器层 ↔ 预条件层', msg: '变步长内迭代预条件每步算子不同，标准 GMRES/PCG 子空间关系失效。', fix: '必须使用柔性 FGMRES(50) 显式保存预条件后基底向量。' }});
  }}
  if (op === 'hcurl' && pr === 'BOOMER_AMG') {{
    issues.push({{ code: 'DE_RHAM_NULLSPACE_AMG_MISMATCH', layers: '离散空间层 ↔ 预条件层', msg: 'H(curl) 旋度算子含有无穷维梯度零空间核，标量 BoomerAMG 光滑器无法衰减梯度模态。', fix: '改用辅助空间预条件 HypreAMS。' }});
  }}
  if (issues.length === 0) {{
    document.getElementById('chk-out').innerHTML = `<div class="card" style="border-color:rgba(34,197,94,0.45)"><span class="pill ok">COMPATIBLE · 三层数学与执行约束全部相容</span></div>`;
  }} else {{
    document.getElementById('chk-out').innerHTML = issues.map(it => `
      <div class="card" style="border-color:rgba(239,68,68,0.45);margin-bottom:8px">
        <div><span class="pill err">REJECTED · ${{it.code}}</span> <span class="sub" style="margin-left:8px">${{it.layers}}</span></div>
        <div class="kv">${{it.msg}}</div>
        <div class="sub"><b>修复建议：</b>${{it.fix}}</div>
      </div>`).join('');
  }}
}}

function presetBadPA() {{
  document.getElementById('chk-op').value = 'spd';
  document.getElementById('chk-asm').value = 'PARTIAL';
  document.getElementById('chk-krylov').value = 'PCG';
  document.getElementById('chk-prec').value = 'BOOMER_AMG';
  runCompatCheck();
}}
function presetBadMinres() {{
  document.getElementById('chk-op').value = 'saddle';
  document.getElementById('chk-asm').value = 'FULL';
  document.getElementById('chk-krylov').value = 'MINRES';
  document.getElementById('chk-prec').value = 'BLOCK_TRI';
  runCompatCheck();
}}
function presetBadCurl() {{
  document.getElementById('chk-op').value = 'hcurl';
  document.getElementById('chk-asm').value = 'FULL';
  document.getElementById('chk-krylov').value = 'PCG';
  document.getElementById('chk-prec').value = 'BOOMER_AMG';
  runCompatCheck();
}}

const QOI_DEFAULTS = {{
  energy_compliance: {{ robust: 1.30, tight: 1.175 }},
  l2_norm: {{ robust: 0.22, tight: 0.205 }},
  u_center: {{ robust: 0.45, tight: 0.388 }}
}};

function onQoiChange() {{
  const q = document.getElementById('uq-qoi').value;
  document.getElementById('uq-ceiling').value = QOI_DEFAULTS[q].robust;
  runUQ();
}}
function setTightUQ() {{
  const q = document.getElementById('uq-qoi').value;
  document.getElementById('uq-ceiling').value = QOI_DEFAULTS[q].tight;
  runUQ();
}}
function setRobustUQ() {{
  const q = document.getElementById('uq-qoi').value;
  document.getElementById('uq-ceiling').value = QOI_DEFAULTS[q].robust;
  runUQ();
}}

async function runUQ() {{
  const qoi = document.getElementById('uq-qoi').value;
  const ceiling = parseFloat(document.getElementById('uq-ceiling').value);
  let rep = null;
  try {{
    const res = await fetch('/api/uq_check', {{ method: 'POST', headers: {{'Content-Type':'application/json'}}, body: JSON.stringify({{qoi_name: qoi, safety_ceiling: ceiling}}) }});
    if (res.ok) rep = await res.json();
  }} catch {{}}
  if (!rep && SNAPSHOT.uq_multi && SNAPSHOT.uq_multi.multi_qoi_a100_25node[qoi]) {{
    const base = SNAPSHOT.uq_multi.multi_qoi_a100_25node[qoi].robust;
    const totUp = base.total_certified_upper_bound;
    const cvarUp = base.cvar_99 + base.disc_error_bound;
    const margin = ceiling - base.disc_error_bound - base.surrogate_trunc_bound - base.mean;
    const v = base.std * base.std;
    const cantelli = margin <= 0 ? 1.0 : (v / (v + margin * margin));
    const tier = totUp <= ceiling ? 'CERTIFIED_ROBUST' : (cvarUp <= ceiling ? 'TAIL_ONLY_EXCEEDANCE' : 'HIGH_PROB_EXCEEDANCE');
    rep = {{
      ...base,
      safety_ceiling: ceiling,
      nominal_passes_ceiling: (base.nominal_qoi + base.disc_error_bound) <= ceiling,
      verdict: base.certified_upper_bound <= ceiling ? 'CERTIFIED_ROBUST' : 'ESCALATE_HITL',
      risk_tier: tier,
      cantelli_exceedance_upper: cantelli
    }};
  }}
  if (!rep) return;
  const tierCls = rep.risk_tier === 'CERTIFIED_ROBUST' ? 'ok' : (rep.risk_tier === 'TAIL_ONLY_EXCEEDANCE' ? 'warn' : 'err');
  document.getElementById('uq-summary-box').innerHTML = `
    <div class="grid">
      <div class="card"><div class="sub">三级风险判定 (Risk Tier)</div><div class="kpi"><span class="pill ${{tierCls}}">${{rep.risk_tier}}</span></div><div class="sub">名义解 ${{rep.nominal_qoi.toFixed(5)}} 是否看似达标: <b>${{rep.nominal_passes_ceiling}}</b> | 签发结论: <code>${{rep.verdict}}</code></div></div>
      <div class="card"><div class="sub">均值 ± 标准差 & 尾部 CVaR99</div><div class="kpi">${{rep.mean.toFixed(5)}} ± ${{rep.std.toFixed(5)}}</div><div class="sub">VaR99 = <b>${{rep.var_99.toFixed(5)}}</b> | CVaR99 (期望尾部均值) = <b>${{rep.cvar_99.toFixed(5)}}</b></div></div>
      <div class="card"><div class="sub">四重认证总上界 vs 安全阈值</div><div class="kpi">${{rep.total_certified_upper_bound.toFixed(5)}}</div><div class="sub">gPC极值 ${{rep.max_surrogate.toFixed(5)}} + 网格间隙 ${{fmt(rep.grid_lipschitz_pad,1)}} + 谱截断 ${{fmt(rep.surrogate_trunc_bound,1)}} + 离散 ${{fmt(rep.disc_error_bound,1)}} | Cantelli 越界概率上界 ≤ <b>${{(rep.cantelli_exceedance_upper*100).toFixed(2)}}%</b></div></div>
      <div class="card"><div class="sub">Sobol 方差分解 & 各向异性阶次推荐</div><div class="kpi">S1=${{(rep.sobol_s1*100).toFixed(1)}}% / S2=${{(rep.sobol_s2*100).toFixed(1)}}%</div><div class="sub">交互项 S12=${{fmt(rep.sobol_s12,2)}} | 推荐各向异性配点阶次: <b>(${{rep.anisotropic_recommended_orders.join(', ')}})</b></div></div>
    </div>`;

  if (SNAPSHOT.uq_multi && SNAPSHOT.uq_multi.smolyak_sparse_grid_scaling) {{
    const sp = Object.values(SNAPSHOT.uq_multi.smolyak_sparse_grid_scaling);
    document.getElementById('uq-sparse-box').innerHTML = `<table><thead><tr><th>参数维数 d</th><th>Smolyak 稀疏网格求解次数</th><th>等精度全张量积次数 (5^d)</th><th>求解次数节省倍数</th><th>总 Sobol 敏感度 S_Ti</th><th>识别出的活跃参数维</th></tr></thead><tbody>` +
      sp.map(r => `<tr><td>${{r.dimension}}D (Level ${{r.level}})</td><td><b>${{r.n_sparse_samples}}</b></td><td>${{r.tensor_equivalent_samples}}</td><td><span class="pill ok">${{r.sample_reduction_factor.toFixed(2)}}× 节省</span></td><td>[${{r.sobol_total.map(v=>(v*100).toFixed(1)+'%').join(', ')}}]</td><td>dim ${{JSON.stringify(r.recommended_active_dims)}}</td></tr>`).join('') + `</tbody></table>`;
  }}
}}

async function runHitlSign(tamper) {{
  const payload = {{
    proposal: {{
      proposal_id: document.getElementById('hitl-id').value,
      action_kind: 'solve_delivery',
      physics_modified: document.getElementById('hitl-phys').value === 'true',
      frozen_target_l2: parseFloat(document.getElementById('hitl-frozen').value),
      proposed_target_l2: parseFloat(document.getElementById('hitl-proposed').value),
      uq_verdict: document.getElementById('hitl-uq').value,
      estimated_dofs: 2146689,
      mpi_ranks: 2
    }},
    reviewer: document.getElementById('hitl-reviewer').value,
    decision: document.getElementById('hitl-decision').value,
    rationale: document.getElementById('hitl-rationale').value,
    simulate_tamper: tamper
  }};
  try {{
    const res = await fetch('/api/hitl/sign', {{ method: 'POST', headers: {{'Content-Type':'application/json'}}, body: JSON.stringify(payload) }});
    if (!res.ok) throw new Error('offline');
    document.getElementById('hitl-out').textContent = JSON.stringify(await res.json(), null, 2);
  }} catch {{
    document.getElementById('hitl-out').textContent = '在线签名与防篡改校验需要本地 HTTP 后端：请运行 `python -m sciagent.hitl_console --serve --port 8766`。';
  }}
}}

renderOverview();
runAdvisor();
runCompatCheck();
runUQ();
</script>
</body>
</html>
"""


def api_advise(body: dict[str, Any]) -> dict[str, Any]:
    op = OperatorStructure(
        pde_family=str(body.get("pde_family", "poisson")),
        dimension=int(body.get("dimension", 3)),
        polynomial_order=int(body.get("polynomial_order", 2)),
        symmetric=bool(body.get("symmetric", True)),
        positive_definite=bool(body.get("positive_definite", True)),
        nonlinear=bool(body.get("nonlinear", False)),
        coupled_fields=int(body.get("coupled_fields", 1)),
        saddle_point=bool(body.get("saddle_point", False)),
        high_contrast_coeff=bool(body.get("high_contrast_coeff", False)),
        mpi_ranks=int(body.get("mpi_ranks", 1)),
        gpu_aware_mpi=bool(body.get("gpu_aware_mpi", False)),
        multi_rhs_horizon=int(body.get("multi_rhs_horizon", 1)),
        backend="cuda",
    )
    rec = recommend_strategy(op)
    return rec.to_dict()


def api_validate_pipeline(body: dict[str, Any]) -> dict[str, Any]:
    op = OperatorStructure(**body["operator"])
    disc = DiscretizationPlan(**body["discretization"])
    solver = SolverPlan(**body["solver"])
    prec = PreconditionerPlan(**body["preconditioner"])
    return validate_pipeline_compatibility(op, disc, solver, prec).to_dict()


def api_uq_check(body: dict[str, Any]) -> dict[str, Any]:
    qoi_name = str(body.get("qoi_name", "energy_compliance"))
    key_map = {"energy_compliance": "compliance", "u_center": "u_center", "l2_norm": "l2_norm"}
    sample_key = key_map.get(qoi_name, "compliance")
    ceiling = float(body.get("safety_ceiling", 1.30))
    rows5 = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_5x5_samples.json")
    rows3 = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_3x3_samples.json")
    uq_meta = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_level5_report.json")
    if not rows5 or not uq_meta:
        raise FileNotFoundError("UQ dataset not archived yet")
    s5 = [UQSample(r["xi1"], r["xi2"], r["prob_weight"], r[sample_key]) for r in rows5]
    s3 = [UQSample(r["xi1"], r["xi2"], r["prob_weight"], r[sample_key]) for r in rows3] if rows3 else None
    disc_bound = 3.0 * abs(float(uq_meta["nominal_n64"][sample_key]) - float(uq_meta["nominal_n32"][sample_key]))
    rep = analyze_2d_gauss_legendre_uq(
        s5,
        qoi_name=qoi_name,
        quadrature_order=5,
        safety_ceiling=ceiling,
        disc_error_bound=disc_bound,
        nominal_qoi=float(uq_meta["nominal_n64"][sample_key]),
        low_order_samples=s3,
    )
    return rep.to_dict()


def api_hitl_sign(body: dict[str, Any]) -> dict[str, Any]:
    p_dict = body["proposal"]
    proposal = ActionProposal(**p_dict)
    policy = evaluate_hitl_policy(proposal)
    receipt = issue_approval_receipt(
        proposal,
        reviewer=str(body["reviewer"]),
        decision=str(body["decision"]),
        rationale=str(body["rationale"]),
    )
    if body.get("simulate_tamper"):
        tampered = ActionProposal(**{**p_dict, "proposed_target_l2": float(proposal.proposed_target_l2) * 10.0})
        try:
            verify_execution_authorization(tampered, receipt)
            tamper_result = {"tamper_blocked": False}
        except ApprovalTamperError as exc:
            tamper_result = {"tamper_blocked": True, "error": str(exc)}
        return {
            "policy": {
                "requires_human_approval": policy.requires_human_approval,
                "status": policy.status,
                "triggered_rules": policy.triggered_rules,
            },
            "receipt": receipt.to_dict(),
            "post_sign_tamper_simulation": tamper_result,
        }
    ok, msg = verify_execution_authorization(proposal, receipt)
    return {
        "policy": {
            "requires_human_approval": policy.requires_human_approval,
            "status": policy.status,
            "triggered_rules": policy.triggered_rules,
        },
        "receipt": receipt.to_dict(),
        "authorization_granted": ok,
        "authorization_status": msg,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-html", type=Path, help="Export standalone interactive HTML dashboard")
    parser.add_argument("--serve", action="store_true", help="Launch live local HITL & UQ HTTP console")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)

    if args.export_html:
        payload = collect_dashboard_payload()
        args.export_html.parent.mkdir(parents=True, exist_ok=True)
        args.export_html.write_text(render_dashboard_html(payload, live_backend=False), encoding="utf-8", newline="\n")
        print(f"Exported interactive dashboard to {args.export_html}")

    if args.serve:
        html_bytes = render_dashboard_html(collect_dashboard_payload(), live_backend=True).encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def _send_json(self, obj: Any, code: int = 200) -> None:
                data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path in ("/", "/index.html"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                elif self.path == "/api/summary":
                    self._send_json(collect_dashboard_payload())
                else:
                    self._send_json({"error": "not found"}, 404)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                try:
                    if self.path == "/api/advise":
                        self._send_json(api_advise(body))
                    elif self.path == "/api/validate_pipeline":
                        self._send_json(api_validate_pipeline(body))
                    elif self.path == "/api/uq_check":
                        self._send_json(api_uq_check(body))
                    elif self.path == "/api/hitl/sign":
                        self._send_json(api_hitl_sign(body))
                    else:
                        self._send_json({"error": "not found"}, 404)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)

        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
        print(f"Serving MFEM Verification & UQ Console at http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
