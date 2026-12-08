"""Frontier 3 orchestration: OpenCASCADE STEP CAD -> Gmsh Q2 mesh -> MFEM CUDA TMOP & PDE verification on A100."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys

import paramiko

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.cad_tmop_a100.verify_cad_tmop import EXACT_CAD_AREA, verify_quadrature_export


REMOTE_HOST = "192.168.0.32"
REMOTE_USER = "hby"
REMOTE_DIR = "/home/hby/a100-dual-20261209/frontiers/cad_tmop_run"
BINARY = "/home/hby/a100-dual-20261209/frontiers/cad_tmop_build/tmop_cad_a100"
RUNTIME_LIB = "/home/hby/mfem-weekly-a100-20261206.NJDnPjpY/runtime"
EVIDENCE_DIR = REPO_ROOT / "evidence" / "frontiers-20261209" / "cad_tmop"


EXPORT_GEO = """SetFactory("OpenCASCADE");
Rectangle(1) = {0.0, 0.0, 0.0, 2.0, 1.0};
Disk(2) = {0.65, 0.50, 0.0, 0.20, 0.20};
Disk(3) = {1.35, 0.50, 0.0, 0.16, 0.16};
BooleanDifference{ Surface{1}; Delete; }{ Surface{2, 3}; Delete; }
Save "bracket_plate.step";
"""


def render_import_geo(h: float) -> str:
    return f"""SetFactory("OpenCASCADE");
v() = ShapeFromFile("bracket_plate.step");
c() = Abs(Boundary{{ Surface{{v()}}; }});
inlet() = {{}};
outlet() = {{}};
bot() = {{}};
top() = {{}};
hole1() = {{}};
hole2() = {{}};
For i In {{0:#c()-1}}
  cid = c(i);
  bb() = BoundingBox Curve{{cid}};
  xmin = bb(0); ymin = bb(1); xmax = bb(3); ymax = bb(4);
  If (xmax < 1e-4)
    inlet() += cid;
  ElseIf (xmin > 2.0 - 1e-4)
    outlet() += cid;
  ElseIf (ymax < 1e-4)
    bot() += cid;
  ElseIf (ymin > 1.0 - 1e-4)
    top() += cid;
  ElseIf (xmax < 1.0)
    hole1() += cid;
  Else
    hole2() += cid;
  EndIf
EndFor
Physical Curve("inlet_dirichlet", 1) = {{inlet()}};
Physical Curve("outlet_dirichlet", 2) = {{outlet()}};
Physical Curve("bottom_neumann", 3) = {{bot()}};
Physical Curve("top_neumann", 4) = {{top()}};
Physical Curve("hole1_neumann", 5) = {{hole1()}};
Physical Curve("hole2_neumann", 6) = {{hole2()}};
Physical Surface("plate_domain", 1) = {{v()}};

Mesh.CharacteristicLengthMin = {h};
Mesh.CharacteristicLengthMax = {h};
Mesh.RecombineAll = 1;
Mesh.SubdivisionAlgorithm = 1;
Mesh.ElementOrder = 2;
Mesh.SecondOrderIncomplete = 0;
Mesh.MshFileVersion = 2.2;
"""


def _parse_kv_lines(stdout: str) -> dict[str, Any]:
    quality: dict[str, dict[str, float]] = {}
    solves: dict[str, dict[str, float]] = {}
    tmop: dict[str, float] = {}
    rejected: dict[str, float | str] = {}
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(",")
        if parts[0] == "quality":
            tag = parts[1]
            d: dict[str, float] = {}
            for kv in parts[2:]:
                k, v = kv.split("=", 1)
                d[k] = int(v) if k.endswith("_qpts") else float(v)
            quality[tag] = d
        elif parts[0] == "solve_summary":
            kv_map = dict(kv.split("=", 1) for kv in parts[1:])
            tag = kv_map.pop("tag")
            solves[tag] = {
                k: int(v) if k in ("ne", "dofs", "iters") else float(v)
                for k, v in kv_map.items()
            }
        elif parts[0] == "tmop_metrics":
            for kv in parts[1:]:
                k, v = kv.split("=", 1)
                tmop[k] = int(v) if k in ("tmop_iters", "tmop_converged") else float(v)
        elif line.startswith("status=REJECTED_INVERTED_MESH"):
            kv_map = dict(kv.split("=", 1) for kv in parts)
            rejected = {"status": kv_map["status"], "min_detJ": float(kv_map["min_detJ"])}
    return {"quality": quality, "solves": solves, "tmop": tmop, "rejected": rejected}


def main() -> int:
    pw = os.environ.get("SSHPW")
    if not pw:
        raise RuntimeError("Set SSHPW environment variable before running.")

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(REMOTE_HOST, username=REMOTE_USER, password=pw, timeout=15)

    try:
        c.exec_command(f"mkdir -p {REMOTE_DIR}")[1].read()
        sftp = c.open_sftp()
        with sftp.file(f"{REMOTE_DIR}/export.geo", "w") as f:
            f.write(EXPORT_GEO)
        hs = [("h1", 0.16), ("h2", 0.08), ("h3", 0.04)]
        for name, h in hs:
            with sftp.file(f"{REMOTE_DIR}/import_{name}.geo", "w") as f:
                f.write(render_import_geo(h))
        sftp.close()

        # Generate STEP + 3 curved Q2 meshes and run TMOP + convergence + inverted-mesh rejection on CUDA GPU 0
        run_cmd = f"""
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH={RUNTIME_LIB}:${{LD_LIBRARY_PATH:-}}
cd {REMOTE_DIR}
/usr/bin/gmsh export.geo -0 -v 2
sha256sum bracket_plate.step > step.sha256
for name in h1 h2 h3; do
    /usr/bin/gmsh import_${{name}}.geo -2 -order 2 -o bracket_${{name}}.msh -v 1
done

echo '=== RUN_TMOP_MAIN ==='
{BINARY} tmop-solve bracket_h2.msh 2 qp_h2_opt.csv

echo '=== RUN_INVERTED_NEG ==='
{BINARY} reject-inverted bracket_h2.msh

echo '=== RUN_CONV_H1 ==='
{BINARY} convergence-solve bracket_h1.msh 2 qp_h1.csv

echo '=== RUN_CONV_H2 ==='
{BINARY} convergence-solve bracket_h2.msh 2 qp_h2.csv

echo '=== RUN_CONV_H3 ==='
{BINARY} convergence-solve bracket_h3.msh 2 qp_h3.csv
for t in h2_opt h1 h2 h3; do gzip -1 -f qp_${{t}}.csv; done
"""
        _, out, err = c.exec_command(run_cmd, timeout=180)
        stdout = out.read().decode("utf-8", "replace")
        stderr = err.read().decode("utf-8", "replace")
        exit_code = out.channel.recv_exit_status()
        if exit_code != 0:
            raise RuntimeError(f"Remote CAD+TMOP run failed ({exit_code}):\n{stdout}\n{stderr}")

        # Download bracket_plate.step and qp exports for independent Python verification
        sftp = c.open_sftp()
        local_step = EVIDENCE_DIR / "bracket_plate.step"
        sftp.get(f"{REMOTE_DIR}/bracket_plate.step", str(local_step))
        local_qps = {}
        for tag in ("h2_opt", "h1", "h2", "h3"):
            dst = Path("D:/mfem-local-tools") / f"cad_qp_{tag}.csv.gz"
            sftp.get(f"{REMOTE_DIR}/qp_{tag}.csv.gz", str(dst))
            local_qps[tag] = verify_quadrature_export(dst)
        sftp.close()

        sections: dict[str, str] = {}
        cur = None
        for line in stdout.splitlines():
            m = re.fullmatch(r"=== ([A-Z0-9_]+) ===", line.strip())
            if m:
                cur = m.group(1)
                sections[cur] = ""
            elif cur is not None:
                sections[cur] += line + "\n"

        tmop_parsed = _parse_kv_lines(sections["RUN_TMOP_MAIN"])
        inv_parsed = _parse_kv_lines(sections["RUN_INVERTED_NEG"])
        conv_rows = []
        for tag, h in (("h1", 0.16), ("h2", 0.08), ("h3", 0.04)):
            key = f"RUN_CONV_{tag.upper()}"
            parsed = _parse_kv_lines(sections[key])
            srow = parsed["solves"]["cad_raw"]
            qrow = parsed["quality"]["cad_raw"]
            vrow = local_qps[tag]
            conv_rows.append({"tag": tag, "h": h, **srow, "min_detJ": qrow["min_detJ"], **vrow})

        for i in range(1, len(conv_rows)):
            prev, curr = conv_rows[i - 1], conv_rows[i]
            h_ratio = math.log2(prev["h"] / curr["h"])
            curr["l2_order"] = math.log2(prev["l2_err"] / curr["l2_err"]) / h_ratio
            curr["h1_order"] = math.log2(prev["h1_semi_err"] / curr["h1_semi_err"]) / h_ratio

        q_dist = tmop_parsed["quality"]["distorted_before_tmop"]
        q_opt = tmop_parsed["quality"]["after_tmop"]
        s_dist = tmop_parsed["solves"]["distorted_before_tmop"]
        s_opt = tmop_parsed["solves"]["after_tmop"]
        tm = tmop_parsed["tmop"]

        assert inv_parsed["rejected"].get("status") == "REJECTED_INVERTED_MESH"
        assert inv_parsed["rejected"]["min_detJ"] < 0.0
        assert q_opt["min_detJ"] > 0.0 and q_opt["inverted_qpts"] == 0
        assert q_opt["mean_mu2"] < q_dist["mean_mu2"]
        assert tm["tmop_converged"] == 1 and tm["final_energy"] < tm["init_energy"]
        assert tm["max_bdr_drift"] <= 1e-12
        assert s_opt["rel_res"] <= 1e-10 and s_opt["l2_err"] <= 1e-4
        assert local_qps["h2_opt"]["area_abs_error"] <= 2e-4

        summary = {
            "step_file": "bracket_plate.step",
            "step_schema": "ISO-10303-21 AP214 OpenCASCADE 7.5.1",
            "exact_cad_area": EXACT_CAD_AREA,
            "inverted_negative_control": inv_parsed["rejected"],
            "tmop_study_h2": {
                "quality_cad_raw": tmop_parsed["quality"]["cad_raw"],
                "quality_distorted": q_dist,
                "quality_after_tmop": q_opt,
                "tmop_solver": tm,
                "pde_distorted": s_dist,
                "pde_after_tmop": s_opt,
                "independent_qp_after_tmop": local_qps["h2_opt"],
            },
            "curved_cad_q2_convergence": conv_rows,
        }
        (EVIDENCE_DIR / "cad_tmop_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(
            f"[CAD+TMOP] min_detJ: {q_dist['min_detJ']:.5f} -> {q_opt['min_detJ']:.5f} | "
            f"TMOP energy: {tm['init_energy']:.4f} -> {tm['final_energy']:.4f} | "
            f"PDE L2: {s_dist['l2_err']:.3e} -> {s_opt['l2_err']:.3e} | "
            f"Q2 finest L2={conv_rows[-1]['l2_err']:.3e} (order={conv_rows[-1]['l2_order']:.2f})",
            flush=True,
        )
        return 0
    finally:
        c.close()


if __name__ == "__main__":
    raise SystemExit(main())
