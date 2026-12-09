"""Orchestrate Coupled Thermal-Fluid Taylor-Green Dissipation Benchmark on A100."""

from __future__ import annotations

import os
from pathlib import Path
import posixpath
import sys

import paramiko

REPO_ROOT = Path(__file__).resolve().parents[2]
REMOTE_HOST = "192.168.0.32"
REMOTE_USER = "hby"
REMOTE_ROOT = "/home/hby/thermal-fluid-20261209"
MFEM_DIR = "/home/hby/a100-dual-20261209/cuda-build/mfem-build"
RUNTIME_LIB = "/home/hby/mfem-weekly-a100-20261206.NJDnPjpY/runtime"
EVIDENCE_DIR = REPO_ROOT / "evidence" / "thermal-fluid-20261209"


def main():
    pw = os.environ["SSHPW"]
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(REMOTE_HOST, username=REMOTE_USER, password=pw, timeout=20)
    try:
        sftp = c.open_sftp()
        for d in (REMOTE_ROOT, f"{REMOTE_ROOT}/data"):
            try:
                sftp.mkdir(d)
            except OSError:
                pass
        for fname in ("CMakeLists.txt", "thermal_fluid_a100.cpp", "verify_thermal_fluid.py"):
            src = REPO_ROOT / "experiments" / "thermal_fluid_a100" / fname
            with sftp.open(posixpath.join(REMOTE_ROOT, fname), "wb") as f:
                f.write(src.read_bytes().replace(b"\r\n", b"\n"))
        sftp.close()

        # Run spatial sequence (n=8,16,32,64 at nsteps=256), temporal sequence (nsteps=16,32,64,128 at n=64),
        # and 2 physics-fault negative controls (no-dissipation, wrong-nu at n=32, nsteps=256) on A100 GPU 0.
        cmd = f"""set -euo pipefail
export PATH=/usr/local/cuda-12.6/bin:$PATH
export LD_LIBRARY_PATH={RUNTIME_LIB}:${{LD_LIBRARY_PATH:-}}
export CUDA_VISIBLE_DEVICES=1

cd {REMOTE_ROOT}
cmake -S . -B build -DCMAKE_PREFIX_PATH={MFEM_DIR}
cmake --build build -j 16

echo "n,nsteps,variant,nu_nominal,kappa_T,dofs,l2_u,l2_T,diss_int_num,diss_int_exact,solve_s" > meta.csv

run_one() {{
  local N=$1 NS=$2 VAR=$3
  local LINE
  LINE=$(./build/thermal_fluid_a100 $N $NS 0.05 0.1 data/${{VAR}}_n${{N}}_s${{NS}} $VAR cuda | grep '^RESULT,')
  echo "$LINE"
  python3 -c '
import sys
kv = dict(item.split("=",1) for item in sys.argv[1].split(",")[1:])
cols = ["n", "nsteps", "variant"]
vals = [kv["n"], kv["nsteps"], kv["variant"], "0.05", "0.1", kv["dofs"], kv["l2_u"], kv["l2_T"], kv["diss_int_num"], kv["diss_int_exact"], kv["solve_s"]]
print(",".join(vals))
' "$LINE" >> meta.csv
}}

for N in 8 16 32 64; do
  run_one $N 256 nominal
done
for NS in 16 32 64 128; do
  run_one 64 $NS nominal
done
run_one 32 256 no-dissipation
run_one 32 256 wrong-nu

python3 -c '
from pathlib import Path
from verify_thermal_fluid import save_compressed_q2_snapshots
for bin_path in sorted(Path("data").glob("*_umid.bin")):
    stem = bin_path.stem[:-5]
    parts = stem.split("_")
    n = int(parts[-2][1:])
    ns = int(parts[-1][1:])
    out_npz = bin_path.with_name(f"{{stem}}_umid_q2.npz")
    save_compressed_q2_snapshots(bin_path, out_npz, n, ns)
    bin_path.unlink()
    print(f"COMPRESSED {{out_npz}} ({{out_npz.stat().st_size / (1024*1024):.2f}} MB)")
'

python3 verify_thermal_fluid.py --meta-csv meta.csv --data-dir data --out-json verdicts.json
"""
        stdin, stdout, stderr = c.exec_command(cmd, timeout=1800)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        rc = stdout.channel.recv_exit_status()
        print("EXIT_CODE:", rc)
        print(out)
        if err.strip():
            print("STDERR:", err)
        if rc != 0:
            sys.exit(rc)

        local_data_dir = EVIDENCE_DIR / "data"
        local_data_dir.mkdir(parents=True, exist_ok=True)
        for old in local_data_dir.iterdir():
            if old.is_file():
                old.unlink()

        sftp = c.open_sftp()
        sftp.get(f"{REMOTE_ROOT}/meta.csv", str(EVIDENCE_DIR / "meta.csv"))
        sftp.get(f"{REMOTE_ROOT}/verdicts.json", str(EVIDENCE_DIR / "verdicts.json"))
        for fname in sorted(sftp.listdir(f"{REMOTE_ROOT}/data")):
            if fname.endswith(".csv") or fname == "nominal_n64_s256_umid_q2.npz":
                sftp.get(f"{REMOTE_ROOT}/data/{fname}", str(local_data_dir / fname))
        sftp.close()
        print("ARCHIVED IN:", EVIDENCE_DIR)
    finally:
        c.close()


if __name__ == "__main__":
    main()
