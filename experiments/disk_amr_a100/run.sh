#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MFEM_DIR:?Set MFEM_DIR to the CUDA-enabled MFEM CMake configuration directory}"
run_dir="${1:?Specify a new output directory}"
mkdir "$run_dir"
cd "$run_dir"
cp "$source_dir"/{CMakeLists.txt,disk_amr.cpp,verify_disk.py,run.sh} .
nvidia-smi -L > gpu.txt
cmake -S . -B build -DMFEM_DIR="$MFEM_DIR" -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc" >configure.log 2>&1
cmake --build build -j2 >build.log 2>&1
./build/disk_amr cuda adaptive 14 >adaptive.csv 2>adaptive.log
./build/disk_amr cuda uniform 6 >uniform.csv 2>uniform.log
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 verify_disk.py . >verification.log
find . -maxdepth 1 -type f ! -name SHA256SUMS -printf '%f\0' | sort -z | xargs -0 sha256sum >SHA256SUMS
