#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
root=${A100_BUILD_DIR:-$repo/third_party/mfem-a100-weekly}
cuda=${CUDA_HOME:-/usr/local/cuda-12.6}
jobs=${JOBS:-8}
revision=d964264cdb9a13e94a201b6c236c7721e0c8765f
archive=hypre-v2.32.0.tar.gz
digest=2277b6f01de4a7d0b01cfe12615255d9640eaa02268565a7ce1a769beab25fa1

mkdir -p "$root"
cd "$root"
root=$PWD
mfem=${MFEM_SOURCE:-$root/mfem-src}
exec 9>"$root/.build.lock"
flock -n 9 || { echo "Another build owns $root" >&2; exit 1; }
if [[ ! -e "$mfem" ]]; then
    git clone --depth 1 --branch v4.10 https://github.com/mfem/mfem.git "$mfem"
fi
if [[ $(git -C "$mfem" rev-parse HEAD) != "$revision" ]] ||
    ! git -C "$mfem" diff --quiet HEAD -- .; then
    echo "Build requires a clean MFEM checkout at $revision" >&2
    exit 1
fi

if [[ ! -f "$archive" ]]; then
    curl --fail --location --retry 2 --output "$archive.tmp" \
        https://codeload.github.com/hypre-space/hypre/tar.gz/refs/tags/v2.32.0
    printf '%s  %s\n' "$digest" "$archive.tmp" | sha256sum --check
    mv -- "$archive.tmp" "$archive"
fi
printf '%s  %s\n' "$digest" "$archive" | sha256sum --check
if [[ ! -d hypre-2.32.0 ]]; then
    tar -xzf "$archive"
fi

cmake -G "Unix Makefiles" -S hypre-2.32.0/src -B hypre-build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$root/hypre-install" \
    -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DHYPRE_WITH_MPI=ON \
    -DHYPRE_WITH_CUDA=ON -DHYPRE_CUDA_SM=80 -DHYPRE_ENABLE_MIXEDINT=ON \
    -DHYPRE_ENABLE_CUBLAS=ON -DHYPRE_WITH_GPU_AWARE_MPI=OFF \
    -DHYPRE_ENABLE_UNIFIED_MEMORY=OFF
cmake --build hypre-build --parallel "$jobs"
cmake --install hypre-build
grep -Eq '^#define HYPRE_USING_CUDA([[:space:]]|$)' hypre-install/include/HYPRE_config.h

cmake -G "Unix Makefiles" -S "$mfem" -B mfem-build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" \
    -DCMAKE_CUDA_ARCHITECTURES=80 -DCUDAToolkit_ROOT="$cuda" \
    -DHYPRE_DIR="$root/hypre-install" -DMFEM_PRECISION=double \
    -DMFEM_USE_CUDA=ON -DMFEM_USE_MPI=ON -DMFEM_USE_OPENMP=OFF \
    -DMFEM_USE_METIS=ON -DMETIS_VERSION_5=ON -DBUILD_SHARED_LIBS=OFF \
    -DMFEM_ENABLE_EXAMPLES=ON -DMFEM_ENABLE_MINIAPPS=OFF
cmake --build mfem-build --parallel "$jobs" --target ex1p ex26p ex6p

cmake -G "Unix Makefiles" -S "$here" -B driver-build \
    -DCMAKE_BUILD_TYPE=Release -DMFEM_DIR="$root/mfem-build" \
    -DCUDAToolkit_ROOT="$cuda"
cmake --build driver-build --parallel "$jobs"
