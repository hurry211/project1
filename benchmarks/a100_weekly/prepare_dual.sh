#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
cuda=${CUDA_HOME:-/usr/local/cuda-12.6}
jobs=${JOBS:-8}
revision=d964264cdb9a13e94a201b6c236c7721e0c8765f

if [[ $# != 1 && $# != 3 ]]; then
    echo "usage: bash prepare_dual.sh fresh-build-root [previous-build-root recorded-mfem-sha256]" >&2
    exit 2
fi

mkdir -- "$1"
root=$(cd "$1" && pwd)
exec > >(tee "$root/build.log") 2>&1
trap 'status=$?; printf "FAILED: build exit %d near line %d\n" "$status" "$LINENO" | tee "$root/FAILED"' ERR
set -x
export A100_BUILD_DIR="$root"

if [[ $# == 3 ]]; then
    if previous=$(cd "$2" && pwd) &&
       printf '%s  %s\n' "$3" "$previous/mfem-build/libmfem.a" | sha256sum --check &&
       [[ $(git -C "$previous/mfem-src" rev-parse HEAD) == "$revision" ]] &&
       git -C "$previous/mfem-src" diff --quiet HEAD -- .; then
        ln -s "$previous"/{mfem-src,mfem-build,hypre-install} "$root/"
    else
        echo "Previous library or source did not match the recorded build. Building in $root."
        bash "$here/build.sh"
    fi
else
    echo "No previous archive digest supplied. Building in $root."
    bash "$here/build.sh"
fi

bash "$here/build-q8.sh"
cmake -S "$here" -B "$root/scaling-driver" \
    -DCMAKE_BUILD_TYPE=Release -DMFEM_DIR="$root/mfem-build" -DCUDAToolkit_ROOT="$cuda"
cmake --build "$root/scaling-driver" --parallel "$jobs"
cmake -S "$repo/experiments/heat_a100" -B "$root/heat-driver" \
    -DCMAKE_BUILD_TYPE=Release -DMFEM_DIR="$root/mfem-build" -DCUDAToolkit_ROOT="$cuda"
cmake --build "$root/heat-driver" --parallel "$jobs"
