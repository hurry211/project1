#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
root=${A100_BUILD_DIR:-$repo/third_party/mfem-a100-weekly}
cuda=${CUDA_HOME:-/usr/local/cuda-12.6}
jobs=${JOBS:-8}

cd "$root"
root=$PWD
exec 9>"$root/.build.lock"
flock -n 9 || { echo "Another build owns $root" >&2; exit 1; }
mkdir -p q8-archive

# Reuse the tested MFEM build and replace only the diffusion CUDA object.
python3 - <<'PY'
from pathlib import Path
import shlex
import shutil
import subprocess

root = Path.cwd()
build = root / "mfem-build"
work = root / "q8-archive"
make_files = build / "CMakeFiles/mfem.dir"
object_name = "bilininteg_diffusion_kernels.cpp.o"
cuda_options = ("CUDA_DEFINES", "CUDA_INCLUDES", "CUDA_FLAGS")
flags = {}
for line in (make_files / "flags.make").read_text().splitlines():
    key, _, value = line.partition("=")
    if key.strip() in cuda_options:
        flags[key.strip()] = shlex.split(value)
for line in (make_files / "build.make").read_text().splitlines():
    if line.startswith("\t") and "-x cu -c " in line and line.endswith("/" + object_name):
        args = shlex.split(line)
        source = args[args.index("-c") + 1]
        compiler = args[:3]
        break
else:
    raise SystemExit(f"MFEM CUDA compile command is missing for {object_name}")
output = work / object_name
command = compiler + [flag for key in cuda_options for flag in flags[key]]
command += ["--maxrregcount=64", "-x", "cu", "-c", source, "-o", str(output)]
subprocess.run(command, cwd=build, check=True)
archive = work / "libmfem-q8.a"
shutil.copyfile(build / "libmfem.a", archive)
subprocess.run(["ar", "rs", str(archive), str(output)], check=True)
PY

cmake -G "Unix Makefiles" -S "$here" -B q8-driver \
    -DCMAKE_BUILD_TYPE=Release -DMFEM_DIR="$root/mfem-build" \
    -DMFEM_ARCHIVE_OVERRIDE="$root/q8-archive/libmfem-q8.a" \
    -DCUDAToolkit_ROOT="$cuda"
cmake --build q8-driver --parallel "$jobs"
