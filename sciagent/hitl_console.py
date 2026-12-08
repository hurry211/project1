"""Interactive Human-in-the-Loop (HITL) approval, Level-5 UQ & verification web console."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any

from sciagent.discretization_advisor import OperatorStructure, recommend_strategy
from sciagent.hitl_gate import (
    ActionProposal,
    ApprovalReceipt,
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
    uq_samples_5 = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_5x5_samples.json")
    uq_samples_3 = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_3x3_samples.json")
    stage2 = _safe_read_json(REPO_ROOT / "evidence" / "stage2-multidiscretization-20261209" / "stage2_summary.json")
    return {
        "blind": blind,
        "gpu_aware": gpu_aware,
        "cad_tmop": cad_tmop,
        "checkpoint": ckpt,
        "uq": uq,
        "uq_samples_5": uq_samples_5,
        "uq_samples_3": uq_samples_3,
        "stage2": stage2,
    }


def render_dashboard_html(payload: dict[str, Any], *, live_backend: bool = False) -> str:
    """Render a standalone Chinese interactive dashboard + HITL approval console."""
    data_json = json.dumps(payload, ensure_ascii=False)
    mode_badge = "在线实测后端 (127.0.0.1)" if live_backend else "离线实证快照 (可配合 python -m sciagent.hitl_console --serve 启动在线签章)"
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MFEM 可信科学计算智能体 · 五级验证与人在回路 (HITL) 控制台</title>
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
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .card h3 {{ margin: 0 0 8px; font-size: 15px; color: var(--accent); }}
  .kpi {{ font-size: 26px; font-weight: 700; margin: 4px 0; font-family: var(--mono); }}
  .sub {{ font-size: 12px; color: var(--muted); line-height: 1.5; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; background: rgba(255,255,255,0.02); }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .pill.ok {{ background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid rgba(34,197,94,0.35); }}
  .pill.warn {{ background: rgba(245,158,11,0.16); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }}
  .pill.err {{ background: rgba(239,68,68,0.16); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }}
  .form-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
  label {{ display: flex; flex-direction: column; gap: 6px; font-size: 12px; color: var(--muted); }}
  input, select, textarea {{ background: #0b1322; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 13px; }}
  .btn {{ background: #0284c7; color: #fff; border: none; border-radius: 8px; padding: 9px 15px; cursor: pointer; font-weight: 600; font-size: 13px; }}
  .btn:hover {{ background: #0369a1; }}
  .btn.warn {{ background: #b45309; }}
  .btn.danger {{ background: #b91c1c; }}
  pre {{ background: #080e1a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; font-family: var(--mono); font-size: 12px; overflow-x: auto; line-height: 1.5; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>MFEM 可信科学计算智能体 · 五级验证与人在回路 (HITL) 控制台</h1>
    <div class="sub">四项工程边界全栈实测：零泄露盲测协议 · CUDA-Aware MPI 双A100 · OpenCASCADE STEP + TMOP · 断点续算 + Level-5 UQ + HITL</div>
  </div>
  <span class="badge">{mode_badge}</span>
</header>
<div class="tabs">
  <button class="tab active" data-tab="overview">1. 四大前沿实测总览</button>
  <button class="tab" data-tab="advisor">2. 离散与预条件智能推荐器</button>
  <button class="tab" data-tab="uq">3. 第五级验证：参数 UQ 与 Sobol</button>
  <button class="tab" data-tab="hitl">4. 人在回路 (HITL) 审批与防篡改签章</button>
</div>
<main>
  <section id="overview" class="panel active">
    <div class="grid" id="kpi-grid"></div>
    <div class="card" style="margin-bottom:16px">
      <h3>前沿 (1)：零泄露盲测协议 (seal / certify / unseal) 外部文献基准验证</h3>
      <div id="blind-table"></div>
    </div>
    <div class="card" style="margin-bottom:16px">
      <h3>前沿 (2)：CUDA-Aware OpenMPI 4.1.6 + HYPRE_WITH_GPU_AWARE_MPI=ON 双 A100 对比</h3>
      <div id="gpuaware-table"></div>
    </div>
    <div class="card" style="margin-bottom:16px">
      <h3>前沿 (3)：OpenCASCADE STEP 复杂几何 + MFEM CUDA PA TMOP 曲边高阶求解</h3>
      <div id="cad-table"></div>
    </div>
    <div class="card">
      <h3>前沿 (4)：CUDA 断点续算 (Bit-Exact Restart) 审计</h3>
      <div id="ckpt-box"></div>
    </div>
  </section>

  <section id="advisor" class="panel">
    <div class="card">
      <h3>结构化离散空间与预条件推荐器 (`DiscretizationAdvisor`)</h3>
      <div class="form-grid" style="margin-bottom:14px">
        <label>PDE 物理族
          <select id="adv-family">
            <option value="poisson">poisson / diffusion (H1 SPD)</option>
            <option value="maxwell">maxwell (H(curl) Nedelec)</option>
            <option value="darcy">grad_div / darcy (H(div) RT)</option>
            <option value="dg">dg (间断伽辽金 SIPG)</option>
            <option value="coupled_reaction_diffusion">多物理场非对称耦合块系统</option>
          </select>
        </label>
        <label>维度 <select id="adv-dim"><option value="2">2D</option><option value="3" selected>3D</option></select></label>
        <label>多项式阶次 p <input id="adv-p" type="number" value="4" min="1" max="10" /></label>
        <label>MPI GPU 卡数 <input id="adv-ranks" type="number" value="2" min="1" max="8" /></label>
        <label>GPU-Aware MPI <select id="adv-ga"><option value="true">开启 (HYPRE_WITH_GPU_AWARE_MPI=ON)</option><option value="false">关闭 (OFF)</option></select></label>
        <label>同算子多右端项数 (RHS) <input id="adv-rhs" type="number" value="1" min="1" max="50" /></label>
      </div>
      <button class="btn" onclick="runAdvisor()">生成推荐策略</button>
      <pre id="adv-out" style="margin-top:12px">点击“生成推荐策略”查看实证依据与降级回退方案。</pre>
    </div>
  </section>

  <section id="uq" class="panel">
    <div class="card">
      <h3>第五级验证：25 节点 2D Gauss-Legendre 随机配点 & Legendre gPC / Sobol 敏感度分析</h3>
      <p class="sub">基于双 A100 实测的 5×5 (25 次 CUDA Q2 求解, 16,641 DOFs) 合规度 QoI 样本，调节安全上限 (Safety Ceiling) 观察系统何时由 CERTIFY 自动转为 ESCALATE_HITL。</p>
      <div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:12px">
        <label style="flex-direction:row;align-items:center">安全上限 ceiling:
          <input id="uq-ceiling" type="number" step="0.005" value="1.30" style="width:110px" />
        </label>
        <button class="btn" onclick="runUQ(parseFloat(document.getElementById('uq-ceiling').value))">重算 Level-5 UQ 判定</button>
        <button class="btn warn" onclick="document.getElementById('uq-ceiling').value='1.0589';runUQ(1.0589)">预设触发 ESCALATE_HITL (1.0589)</button>
        <button class="btn" onclick="document.getElementById('uq-ceiling').value='1.30';runUQ(1.30)">预设 CERTIFIED_ROBUST (1.30)</button>
      </div>
      <div id="uq-summary-box"></div>
    </div>
  </section>

  <section id="hitl" class="panel">
    <div class="card">
      <h3>人在回路 (HITL) 策略检查与 SHA-256 防篡改审批签章</h3>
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
    {{ title: '前沿 (1) 盲测协议', val: b ? (b.all_false_acceptance_zero ? '0% 误交付' : '异常') : '待运行', sub: b ? `${{b.cases.length}} 个文献盲测 + ${{Object.keys(b.negative_controls).length}} 项负控制拦截` : '运行 blind_suite' }},
    {{ title: '前沿 (2) GPU-Aware MPI', val: g ? (g.all_consistent_dofs_and_l2 ? '已实测验证' : '待检') : '编译/运行中', sub: g ? g.topology_notes : 'OpenMPI 4.1.6 CUDA + HYPRE 2.32.0' }},
    {{ title: '前沿 (3) STEP CAD + TMOP', val: c ? `${{(c.tmop_study_h2.tmop_solver.init_energy / c.tmop_study_h2.tmop_solver.final_energy).toFixed(2)}}× 能量下降` : '待运行', sub: c ? `弯曲边界漂移 = ${{c.tmop_study_h2.tmop_solver.max_bdr_drift}}` : 'OpenCASCADE 7.5.1 + CUDA TMOP' }},
    {{ title: '前沿 (4) 断点续算 + Level-5 UQ', val: ck ? `||Δu||=${{fmt(ck.bit_exact_diff.l2_diff, 1)}}` : '待运行', sub: uq ? `Sobol S1=${{uq.scenario_robust.sobol_s1.toFixed(3)}}, S2=${{uq.scenario_robust.sobol_s2.toFixed(3)}}` : '25 节点 Gauss-Legendre' }}
  ];
  document.getElementById('kpi-grid').innerHTML = kpis.map(k =>
    `<div class="card"><div class="sub">${{k.title}}</div><div class="kpi">${{k.val}}</div><div class="sub">${{k.sub}}</div></div>`
  ).join('');

  if (b) {{
    document.getElementById('blind-table').innerHTML = `<table><thead><tr><th>挑战算例</th><th>输入格式</th><th>解封前决策</th><th>解封审计结论</th><th>估计误差上界</th><th>真实 L2 误差</th><th>目标容差</th></tr></thead><tbody>` +
      b.cases.map(r => `<tr><td>${{r.challenge_id}}</td><td>${{r.format}}</td><td><span class="pill ${{r.delivery_decision==='DELIVER'?'ok':'warn'}}">${{r.delivery_decision}}</span></td><td>${{r.audit_verdict}}</td><td>${{fmt(r.certified_upper_est,3)}}</td><td>${{fmt(r.true_l2,3)}}</td><td>${{fmt(r.target_l2,2)}}</td></tr>`).join('') + `</tbody></table>`;
  }}
  if (g) {{
    document.getElementById('gpuaware-table').innerHTML = `<p class="sub">${{g.topology_notes}} | 原始设备指针 ping-pong 8 MiB: ${{g.smoke_dual_sys.direct_ms.toFixed(3)}} ms (${{g.smoke_dual_sys.direct_gbps.toFixed(2)}} GiB/s) vs Host-Staged ${{g.smoke_dual_sys.staged_ms.toFixed(3)}} ms</p>` +
      `<table><thead><tr><th>离散与网格</th><th>方法</th><th>DOFs</th><th>1-GPU (s)</th><th>2-GPU OFF (s)</th><th>2-GPU ON (s)</th><th>ON / OFF 加速比</th></tr></thead><tbody>` +
      g.physical_dual_a100.map(r => `<tr><td>Q${{r.p}} n=${{r.n}}</td><td>${{r.method}}</td><td>${{r.dofs.toLocaleString()}}</td><td>${{r.np1_baseline.medians.reused_s.toFixed(4)}}</td><td>${{r.np2_off.medians.reused_s.toFixed(4)}}</td><td>${{r.np2_on.medians.reused_s.toFixed(4)}}</td><td><b>${{r.speedup_on_vs_off.reused_s.toFixed(3)}}×</b></td></tr>`).join('') + `</tbody></table>`;
  }}
  if (c) {{
    document.getElementById('cad-table').innerHTML = `<p class="sub">精确 CAD 解析面积 = ${{c.exact_cad_area.toFixed(8)}} | 畸变网格 TMOP_Metric 能量 ${{c.tmop_study_h2.tmop_solver.init_energy.toFixed(2)}} → ${{c.tmop_study_h2.tmop_solver.final_energy.toFixed(2)}} | 负控制 min_detJ=${{c.inverted_negative_control.min_detJ.toFixed(5)}} 已拦截</p>` +
      `<table><thead><tr><th>网格加密级</th><th>单元数</th><th>Q2 DOFs</th><th>独立 Python 面积误差</th><th>独立 L2 误差 (收敛阶)</th><th>独立 H1 半范误差 (收敛阶)</th></tr></thead><tbody>` +
      c.curved_cad_q2_convergence.map(r => `<tr><td>${{r.tag}} (h=${{r.h}})</td><td>${{r.ne}}</td><td>${{r.dofs}}</td><td>${{fmt(r.area_abs_error,2)}}</td><td>${{fmt(r.independent_l2_error,3)}} (${{r.l2_order ? r.l2_order.toFixed(2) : '—'}})</td><td>${{fmt(r.independent_h1_semi_error,3)}} (${{r.h1_order ? r.h1_order.toFixed(2) : '—'}})</td></tr>`).join('') + `</tbody></table>`;
  }}
  if (ck) {{
    document.getElementById('ckpt-box').innerHTML = `<p class="sub">${{ck.pde}}</p>` +
      `<p>连续跑至 T=0.5 误差: <code>${{fmt(ck.continuous_0_to_200.l2_err,4)}}</code> | 在 step=100 检查点重启跑至 T=0.5 与连续运行差异: <span class="pill ok">L2 diff = ${{fmt(ck.bit_exact_diff.l2_diff,2)}} / max_abs = ${{fmt(ck.bit_exact_diff.max_abs_diff,2)}}</span> | 篡改检查点 SHA-256 拦截: <span class="pill ok">${{ck.tampered_checkpoint_rejected}}</span></p>`;
  }}
}}

async function runAdvisor() {{
  const payload = {{
    pde_family: document.getElementById('adv-family').value,
    dimension: parseInt(document.getElementById('adv-dim').value),
    polynomial_order: parseInt(document.getElementById('adv-p').value),
    mpi_ranks: parseInt(document.getElementById('adv-ranks').value),
    gpu_aware_mpi: document.getElementById('adv-ga').value === 'true',
    multi_rhs_horizon: parseInt(document.getElementById('adv-rhs').value)
  }};
  try {{
    const res = await fetch('/api/advise', {{ method: 'POST', headers: {{'Content-Type':'application/json'}}, body: JSON.stringify(payload) }});
    if (!res.ok) throw new Error('offline');
    document.getElementById('adv-out').textContent = JSON.stringify(await res.json(), null, 2);
  }} catch {{
    document.getElementById('adv-out').textContent = '当前为离线静态 HTML 快照。请运行 `python -m sciagent.hitl_console --serve --port 8766` 启动真实 Python 策略引擎后端。\\n\\n输入结构：' + JSON.stringify(payload, null, 2);
  }}
}}

async function runUQ(ceiling) {{
  let rep = null;
  try {{
    const res = await fetch('/api/uq_check', {{ method: 'POST', headers: {{'Content-Type':'application/json'}}, body: JSON.stringify({{safety_ceiling: ceiling}}) }});
    if (res.ok) rep = await res.json();
  }} catch {{}}
  if (!rep && SNAPSHOT.uq) {{
    rep = ceiling <= 1.15 ? SNAPSHOT.uq.scenario_escalate_hitl : SNAPSHOT.uq.scenario_robust;
  }}
  if (!rep) return;
  const cls = rep.verdict === 'CERTIFIED_ROBUST' ? 'ok' : 'warn';
  document.getElementById('uq-summary-box').innerHTML = `
    <div class="grid">
      <div class="card"><div class="sub">第 5 级决策</div><div class="kpi"><span class="pill ${{cls}}">${{rep.verdict}}</span></div><div class="sub">确定性名义解 ${{rep.nominal_qoi.toFixed(5)}} 是否看似通过: <b>${{rep.nominal_passes_ceiling}}</b></div></div>
      <div class="card"><div class="sub">均值 ± 标准差</div><div class="kpi">${{rep.mean.toFixed(5)}} ± ${{rep.std.toFixed(5)}}</div><div class="sub">离散误差界 = ${{fmt(rep.disc_error_bound,2)}}</div></div>
      <div class="card"><div class="sub">认证最坏上界 (gPC Max + Disc)</div><div class="kpi">${{rep.certified_upper_bound.toFixed(5)}}</div><div class="sub">安全上限 ceiling = ${{rep.safety_ceiling.toFixed(4)}}</div></div>
      <div class="card"><div class="sub">一阶 Sobol 敏感度</div><div class="kpi">S1=${{(rep.sobol_s1*100).toFixed(1)}}% / S2=${{(rep.sobol_s2*100).toFixed(1)}}%</div><div class="sub">耦合项 S12=${{fmt(rep.sobol_s12,2)}}</div></div>
    </div>`;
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
runUQ(1.30);
</script>
</body>
</html>
"""


def api_advise(body: dict[str, Any]) -> dict[str, Any]:
    op = OperatorStructure(
        pde_family=str(body.get("pde_family", "poisson")),
        dimension=int(body.get("dimension", 3)),
        polynomial_order=int(body.get("polynomial_order", 2)),
        mpi_ranks=int(body.get("mpi_ranks", 1)),
        gpu_aware_mpi=bool(body.get("gpu_aware_mpi", False)),
        multi_rhs_horizon=int(body.get("multi_rhs_horizon", 1)),
        backend="cuda",
    )
    rec = recommend_strategy(op)
    return rec.__dict__


def api_uq_check(body: dict[str, Any]) -> dict[str, Any]:
    ceiling = float(body.get("safety_ceiling", 0.22))
    rows5 = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_5x5_samples.json")
    rows3 = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_3x3_samples.json")
    uq_meta = _safe_read_json(FRONTIERS_DIR / "uq_checkpoint" / "uq_level5_report.json")
    if not rows5 or not uq_meta:
        raise FileNotFoundError("UQ dataset not archived yet")
    s5 = [UQSample(r["xi1"], r["xi2"], r["prob_weight"], r["compliance"]) for r in rows5]
    s3 = [UQSample(r["xi1"], r["xi2"], r["prob_weight"], r["compliance"]) for r in rows3] if rows3 else None
    rep = analyze_2d_gauss_legendre_uq(
        s5,
        qoi_name="energy_compliance",
        quadrature_order=5,
        safety_ceiling=ceiling,
        disc_error_bound=float(uq_meta["disc_error_bound"]),
        nominal_qoi=float(uq_meta["nominal_n64"]["compliance"]),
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
                    elif self.path == "/api/uq_check":
                        self._send_json(api_uq_check(body))
                    elif self.path == "/api/hitl/sign":
                        self._send_json(api_hitl_sign(body))
                    else:
                        self._send_json({"error": "not found"}, 404)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, 400)

        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
        print(f"Serving MFEM HITL & Level-5 UQ Console at http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
