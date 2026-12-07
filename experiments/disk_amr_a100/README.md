# 圆盘 Dirichlet AMR 的 A100 对照

使用 CUDA 版 MFEM，网格由内方块和八段外环构成。MFEM 用 Q2 几何、Q1 解空间和非协调局部加密。稀疏矩阵乘采用 cuSPARSE，使用同一原生二进制运行自适应和均匀加密。网格操作和独立验收在主机执行。

```bash
cmake -S . -B build -DMFEM_DIR="$MFEM_DIR" -DCMAKE_EXE_LINKER_FLAGS="-static-libstdc++ -static-libgcc"
cmake --build build -j2
CUDA_VISIBLE_DEVICES=1 ./build/disk_amr cuda adaptive 14 > adaptive.csv
CUDA_VISIBLE_DEVICES=1 ./build/disk_amr cuda uniform 6 > uniform.csv
python3 verify_disk.py .
```

每轮加密后将圆周上的几何自由度投影回精确圆。验收器用导出的 Q2 几何和 Q1 场独立积分面积、周长、径向偏差、外法向、曲边几何上的受限弱残差和精确圆盘上的 L2 误差。粗解插值按导出的参考父子映射复核。计时记录包含 GPU 求解的原生流程时间和独立复算时间。

可用一个入口重跑整个圆盘 Dirichlet 对照。下面的 GPU 编号应根据服务器的空闲卡调整。

```bash
CUDA_VISIBLE_DEVICES=1 MFEM_DIR=/path/to/cuda/mfem-build bash experiments/disk_amr_a100/run.sh runs/disk-amr-rerun
```

## A100 验收结果

在精确圆盘 L2 目标 0.006 下，AMR 用 94 个真自由度，均匀加密用 3,137 个。含独立复核的累计时间分别为 3.31 秒与 11.67 秒。

[均匀加密与逐轮 AMR 验收](qualification.json) · [前 21 道题回归](regression.json)
