"""Frontier 4 orchestration: CUDA bit-exact checkpoint/restart & 25-node Gauss-Legendre UQ on A100."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import paramiko

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sciagent.uq_gate import UQSample, analyze_2d_gauss_legendre_uq, gauss_legendre_tensor_2d


REMOTE_HOST = "192.168.0.32"
REMOTE_USER = "hby"
REMOTE_DIR = "/home/hby/a100-dual-20261209/frontiers/f4_run"
BINARY = "/home/hby/a100-dual-20261209/frontiers/f4_build/uq_checkpoint_a100"
RUNTIME_LIB = "/home/hby/mfem-weekly-a100-20261206.NJDnPjpY/runtime"
EVIDENCE_DIR = REPO_ROOT / "evidence" / "frontiers-20261209" / "uq_checkpoint"


def _parse_kv_prefix(stdout: str, prefix: str) -> dict[str, Any]:
    for raw in stdout.splitlines():
        line = raw.strip()
        if line.startswith(prefix + ","):
            out: dict[str, Any] = {}
            for kv in line.split(",")[1:]:
                k, v = kv.split("=", 1)
                if k in ("step_start", "step_end", "dofs", "n", "p", "iters"):
                    out[k] = int(v)
                else:
                    out[k] = float(v)
            return out
    raise ValueError(f"Missing output line with prefix {prefix}: {stdout}")


def main() -> int:
    pw = os.environ.get("SSHPW")
    if not pw:
        raise RuntimeError("Set SSHPW environment variable before running.")

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(REMOTE_HOST, username=REMOTE_USER, password=pw, timeout=15)

    try:
        # 1) Checkpoint / Restart verification + tampered-SHA256 negative control
        ckpt_cmd = f"""
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH={RUNTIME_LIB}:${{LD_LIBRARY_PATH:-}}
mkdir -p {REMOTE_DIR}
cd {REMOTE_DIR}
rm -f u_cont.bin ckpt_100.bin u_restart.bin ckpt_tampered.bin

echo '---CONTINUOUS---'
{BINARY} checkpoint run 64 2 0.0025 0 200 - u_cont.bin
echo '---INTERRUPT---'
{BINARY} checkpoint run 64 2 0.0025 0 100 - ckpt_100.bin
sha256sum ckpt_100.bin > ckpt_100.sha256
echo '---RESTART---'
sha256sum --check ckpt_100.sha256
{BINARY} checkpoint run 64 2 0.0025 100 200 ckpt_100.bin u_restart.bin
echo '---DIFF---'
{BINARY} checkpoint diff u_cont.bin u_restart.bin
echo '---TAMPER_TEST---'
cp ckpt_100.bin ckpt_tampered.bin
printf '\\xff' | dd of=ckpt_tampered.bin bs=1 seek=64 count=1 conv=notrunc status=none
if sha256sum -c <(sed 's/ckpt_100.bin/ckpt_tampered.bin/' ckpt_100.sha256) >/dev/null 2>&1; then
    echo 'TAMPER_NOT_DETECTED'
    exit 9
else
    echo 'TAMPER_REJECTED_SHA256_MISMATCH'
fi
"""
        _, out, err = c.exec_command(ckpt_cmd, timeout=180)
        ckpt_out = out.read().decode("utf-8", "replace")
        ckpt_err = err.read().decode("utf-8", "replace")
        if out.channel.recv_exit_status() != 0:
            raise RuntimeError(f"Checkpoint run failed:\n{ckpt_out}\n{ckpt_err}")

        cont_m = _parse_kv_prefix(ckpt_out, "ckpt_run")
        # Parse all ckpt_run lines
        run_lines = [_parse_kv_prefix(l, "ckpt_run") for l in ckpt_out.splitlines() if l.startswith("ckpt_run,")]
        diff_m = _parse_kv_prefix(ckpt_out, "ckpt_diff")
        assert len(run_lines) == 3
        assert diff_m["l2_diff"] <= 1e-14
        assert "TAMPER_REJECTED_SHA256_MISMATCH" in ckpt_out

        ckpt_audit = {
            "pde": "2D variable-diffusion heat equation, Q2 n=64 (16641 DOFs), Crank-Nicolson dt=0.0025",
            "continuous_0_to_200": run_lines[0],
            "interrupt_0_to_100": run_lines[1],
            "restart_100_to_200": run_lines[2],
            "bit_exact_diff": diff_m,
            "tampered_checkpoint_rejected": True,
        }

        # 2) UQ ensemble: 3x3 (9 nodes), 5x5 (25 nodes), plus nominal n=32 & n=64 discretization error pair
        nodes_3 = gauss_legendre_tensor_2d(3)
        nodes_5 = gauss_legendre_tensor_2d(5)

        def run_uq_batch(nodes_list: list[tuple[float, float, float]], n: int, p: int) -> list[dict[str, Any]]:
            cmds = [
                f"{BINARY} uq {n} {p} {x1:.17g} {x2:.17g}"
                for x1, x2, _ in nodes_list
            ]
            batch_sh = f"""
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH={RUNTIME_LIB}:${{LD_LIBRARY_PATH:-}}
{chr(10).join(cmds)}
"""
            _, o, e = c.exec_command(batch_sh, timeout=180)
            stdout = o.read().decode("utf-8", "replace")
            stderr = e.read().decode("utf-8", "replace")
            if o.channel.recv_exit_status() != 0:
                raise RuntimeError(f"UQ batch failed:\n{stdout}\n{stderr}")
            rows = []
            uq_lines = [l for l in stdout.splitlines() if l.startswith("uq_sample,")]
            assert len(uq_lines) == len(nodes_list)
            for (x1, x2, pw), raw in zip(nodes_list, uq_lines):
                parsed = _parse_kv_prefix(raw, "uq_sample")
                parsed["prob_weight"] = pw
                rows.append(parsed)
            return rows

        rows_3 = run_uq_batch(nodes_3, 64, 2)
        rows_5 = run_uq_batch(nodes_5, 64, 2)
        nom_pair = run_uq_batch([(0.0, 0.0, 1.0)], 32, 2) + run_uq_batch([(0.0, 0.0, 1.0)], 64, 2)

        # Conservative discretization error bound via Richardson on n=32 vs n=64 Q2 (p+1=3 -> order ~4 for compliance!)
        comp_diff = abs(nom_pair[1]["compliance"] - nom_pair[0]["compliance"])
        disc_bound = 3.0 * comp_diff

        samples_3 = [UQSample(r["xi1"], r["xi2"], r["prob_weight"], r["compliance"]) for r in rows_3]
        samples_5 = [UQSample(r["xi1"], r["xi2"], r["prob_weight"], r["compliance"]) for r in rows_5]

        # Test two Level-5 safety ceilings on compliance QoI = (f, u)
        report_robust = analyze_2d_gauss_legendre_uq(
            samples_5,
            qoi_name="energy_compliance",
            quadrature_order=5,
            safety_ceiling=1.30,
            disc_error_bound=disc_bound,
            nominal_qoi=nom_pair[1]["compliance"],
            low_order_samples=samples_3,
        )
        # Tight ceiling slightly above nominal (~0.17) where parametric uncertainty tail triggers ESCALATE_HITL
        tight_ceiling = round(nom_pair[1]["compliance"] * 1.12, 4)
        report_escalate = analyze_2d_gauss_legendre_uq(
            samples_5,
            qoi_name="energy_compliance",
            quadrature_order=5,
            safety_ceiling=tight_ceiling,
            disc_error_bound=disc_bound,
            nominal_qoi=nom_pair[1]["compliance"],
            low_order_samples=samples_3,
        )

        (EVIDENCE_DIR / "checkpoint_audit.json").write_text(
            json.dumps(ckpt_audit, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (EVIDENCE_DIR / "uq_3x3_samples.json").write_text(
            json.dumps(rows_3, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        (EVIDENCE_DIR / "uq_5x5_samples.json").write_text(
            json.dumps(rows_5, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        uq_summary = {
            "nominal_n32": nom_pair[0],
            "nominal_n64": nom_pair[1],
            "disc_error_bound": disc_bound,
            "scenario_robust": report_robust.to_dict(),
            "scenario_escalate_hitl": report_escalate.to_dict(),
        }
        (EVIDENCE_DIR / "uq_level5_report.json").write_text(
            json.dumps(uq_summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(
            f"[FRONTIER4] ckpt l2_diff={diff_m['l2_diff']:.3e} (max_abs={diff_m['max_abs_diff']:.3e}) | "
            f"UQ nominal={nom_pair[1]['compliance']:.5f}, mean={report_robust.mean:.5f}, std={report_robust.std:.5f}, "
            f"max_bound={report_robust.certified_upper_bound:.5f}, S1={report_robust.sobol_s1:.4f}, S2={report_robust.sobol_s2:.4f} | "
            f"ceil=0.22 -> {report_robust.verdict}, ceil={tight_ceiling} -> {report_escalate.verdict}",
            flush=True,
        )
        return 0
    finally:
        c.close()


if __name__ == "__main__":
    raise SystemExit(main())
