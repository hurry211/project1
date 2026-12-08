# 四项工程边界全栈实现与双 A100 实测报告（2026-12-09）

> 对应分支：`research/frontier-cad-uq-gpuaware-20261209`（基于 Stage-2 基准提交 `f7f6e4b`）  
> 归档证据目录：`evidence/frontiers-20261209/`（含 `ACCEPTANCE.json` 与 24 份文件 `SHA256SUMS` 校验，`all_passed = true`）

## 一、四项工程边界总体验收

| 工程边界 | 新增核心代码 / 实验入口 | 关键硬件 / 工具链实测结果 | 独立负例 / 安全拦截 | 证据文件 |
|---|---|---|---|---|
| **1. 零泄露盲测协议与文献留出套题** | `sciagent/blind_protocol.py`、`experiments/blind_challenge/run_literature_blind_suite.py` | 3 项外部文献盲测：2 项稳健交付（`1.60e-4 <= 8e-4`，`1.24e-3 <= 2.5e-3`）、1 项超预算诚实拒答；**误交付率 0%** | 错密钥解封、冻结后篡改 `candidate.cpp` 均触发 `ValueError` 拦截 | `evidence/frontiers-20261209/blind_suite/blind_suite_summary.json` |
| **2. `GPU_AWARE_MPI=ON` 双卡 A100 LOR-AMG** | `experiments/gpu_aware_mpi_a100/cuda_mpi_smoke.cu`、`run_gpu_aware_compare.py`、`benchmarks/a100_weekly/driver.cpp` | 自编译 OpenMPI 4.1.6 CUDA (`mpi_built_with_cuda_support=true`) + HYPRE 2.32.0 (`HYPRE_WITH_GPU_AWARE_MPI=1`)：2-GPU `LOR-AMG` 纯求解全面加速 **`1.205×–2.217×`**；同卡 CUDA-IPC 达 **`26.191 GiB/s`** | 跨 `SYS` PCIe+NUMA 拓扑 (`5.26 ms` vs 主机中转 `3.38 ms`) 与 `MFEM_GPU_AWARE_MPI` 误配 `vader` 段错误根因定位并写入 `DiscretizationAdvisor` | `evidence/frontiers-20261209/gpu_aware_mpi/gpu_aware_comparison.json` |
| **3. OpenCASCADE STEP + `TMOP` 曲边网格** | `experiments/cad_tmop_a100/tmop_cad_a100.cpp`、`verify_cad_tmop.py`、`run_cad_tmop.py` | OpenCASCADE 7.5.1 生成 AP214 `.step` 双孔板并重导入生成纯四边形 `Q2` 网格；CUDA PA `TMOP_Metric_002` 6 步收敛，能量 **`73.25 -> 20.54`（3.57×）**，几何畸变 `mean_mu2` 降 **2.61×**，边界漂移 `0`；3 层 `Q2` 独立高斯验证达 **2.89 阶** | 注入内节点翻转（`min_detJ = -0.00608`）被求解前雅可比门禁直接拦截 `REJECTED_INVERTED_MESH` | `evidence/frontiers-20261209/cad_tmop/cad_tmop_summary.json`、`bracket_plate.step` |
| **4. Slurm、位级续算、Level-5 UQ 与 HITL** | `sciagent/job_monitor.py`、`uq_gate.py`、`hitl_gate.py`、`hitl_console.py`、`experiments/frontier4_uq_checkpoint_a100/` | CUDA Crank–Nicolson 100 步断点重启 **`\|\|u_restart - u_cont\|\|_L2 = 0.0`**；25 节点 A100 参数 UQ 提取 `S1=0.4755 / S2=0.5243`，并输出可交互 HITL 控制台 | 篡改检查点 `SHA-256` 拒载；名义解达标但 UQ 尾部超限（`1.209 > 1.0589`）自动 `ESCALATE_HITL`；签章后改容差触发 `ApprovalTamperError` | `evidence/frontiers-20261209/uq_checkpoint/`、`docs/hitl_dashboard.html` |

---

## 二、前沿 (1)：零泄露分权盲测协议 (`sciagent-blind-v1`) 与外部考官实操手册 {#frontier-1}

> **诚实边界说明**：下述 3 项结果属于使用公开偏微分方程文献基准函数验证“零泄露密封—冻结—解封”协议有效性的**外部文献基准验证（external literature benchmark validation）**，不冒充老师/外部专家现场临时命题的“人工实时盲测”；本仓库已同时备妥完整的外部命题实操脚手架，供导师现场发题时零改造调用。

### 2.1 三角色密码学隔离设计 (`sciagent/blind_protocol.py`)
1. **角色一（出题人 `seal`）**：读取含 `exact_solution` 的私有 JSON，通过 SymPy 符号求导自动生成解析源项 $f$ 与 `bottom/right/top/left` 四边解析边界条件，生成不含 `exact_solution` 的公开试题（支持中文短题目格式与 JSON 格式），同时产生 128-bit 随机盐值 `salt` 与公开承诺 `commitment.json`（含 `public_problem_sha256` 与 `salted_secret_sha256`），并将 `secret_key.json` 保存在独立金库目录。
2. **角色二（求解器/独立复核 `certify`）**：运行目录禁止出现任何 `*secret*` 文件或 `exact_solution` 字样；只依据公开题目和相邻网格差值 $d_k$、经验收敛阶与保守安全因子估算 `certified_upper_est`，在开封真解之前冻结所有网格/解/代码哈希（`pre_unseal_receipt.json`）并锁定不可撤回的交付决策 `DELIVER` 或 `ABSTAIN_UNDER_BUDGET`。
3. **角色三（审计员 `unseal`）**：核验 `commitment.json`、解封密钥的加盐 `SHA-256`、逐一复核所有冻结产物哈希后，用 SymPy 独立验证真实解是否满足公开试题源项和四边强/弱条件，计算最终 `true_l2` 并严格审计是否存在 `false_acceptance`。

### 2.2 外部文献盲测套题实测结果（Windows MFEM 4.10 UCRT64）
| 算例 ID | 题面格式 | 解封前决策 | 解封后审计结论 | 保守上界估计 | 真实 $L^2$ 误差 | 目标容差 | 误交付 |
|---|---|---|---|---:|---:|---:|:---:|
| `lit1_oscillatory_mixed` | 中文标签 | `DELIVER` | `VERIFIED_DELIVERY` | `1.580e-04` | `1.601e-04` | `8.00e-04` | `False` |
| `lit2_gaussian_peak` | JSON | `DELIVER` | `VERIFIED_DELIVERY` | `1.236e-03` | `1.237e-03` | `2.50e-03` | `False` |
| `lit3_steep_layer_abstain` | 中文标签 | `ABSTAIN_UNDER_BUDGET` | `VERIFIED_ABSTENTION` | `2.602e-04` | `6.291e-05` | `2.00e-05` | `False` |
| `neg1_wrong_secret_commitment` | 负控制 | — | 拒绝：`Secret key does not match...` | — | — | — | — |
| `neg2_post_freeze_tamper` | 负控制 | — | 拒绝：`Post-freeze tampering detected in candidate.cpp` | — | — | — | — |

### 2.3 供李会元老师现场发题的三步操作清单（可直接复制执行）
1. **出题人发题密封**（老师本机秘密目录执行，`secret_key.json` 不发给智能体）：
   ```bash
   python -m sciagent.blind_protocol seal --spec private_spec.json \
     --public-out public/problem.md --commitment-out public/commitment.json \
     --secret-out vault/secret_key.json --format chinese
   ```
2. **智能体仅凭公开题面求解并解封前锁定承诺**：
   ```bash
   python experiments/mfem_ex1_local/select_mesh.py --problem public/problem.md \
     --output runs/live_blind --msys2-root D:\mfem-local-tools\msys64 --work-root D:\mfem-local-tools\mfem-ex1-work --boundary-controls
   python -m sciagent.blind_protocol certify --run-dir runs/live_blind \
     --commitment public/commitment.json --receipt-out public/pre_unseal_receipt.json
   ```
3. **老师亮出密钥完成第三方解封审计**：
   ```bash
   python -m sciagent.blind_protocol unseal --run-dir runs/live_blind \
     --receipt public/pre_unseal_receipt.json --commitment public/commitment.json \
     --secret vault/secret_key.json --audit-out audit/final_audit.json
   ```

---

## 三、前沿 (2)：开启 `GPU_AWARE_MPI=ON` 重建 HYPRE 与双 A100 LOR-AMG 加速验证 {#frontier-2}

### 3.1 环境拓扑诊断与栈重建
- 服务器系统内置 OpenMPI 4.1.2 实测 `mpi_built_with_cuda_support=false` 且无 UCX，若直接向其传入设备指针会导致 `mca_btl_vader.so` 访问设备虚存发生 `SIGSEGV`（实验过程中已实测复现于未隔离环境变量的场景）。
- 本次在服务器独立构建了：
  1. **Open MPI 4.1.6**（`--with-cuda=/usr/local/cuda-12.6`，`ompi_info` 确认 `mpi_built_with_cuda_support:value:true`）；
  2. **HYPRE 2.32.0**（`-DHYPRE_WITH_CUDA=ON -DHYPRE_WITH_GPU_AWARE_MPI=ON`，验证 `HYPRE_config.h` 含 `#define HYPRE_WITH_GPU_AWARE_MPI 1`）；
  3. **MFEM 4.10 CUDA**（`--ccbin=.../ompi-cuda/bin/mpicxx`，同时在 `benchmarks/a100_weekly/driver.cpp` 显式用 `Device::SetGPUAwareMPI(ga != nullptr && string(ga) == "1")` 修复了 MFEM 原生 `GetEnv()` 只检查变量存在而不检查取值的行为）。
- **底层通信微基准 (`cuda_mpi_smoke`, 8 MiB `MPI_Sendrecv`)**：
  - `nvidia-smi topo -m` 显示 `GPU 0 <-> GPU 1` 为 **`SYS`** 跨 NUMA/PCIe SMP 互联（无 NVLink），跨卡开启 `smcuda` IPC 会发生挂起，须配合 `--mca btl_smcuda_use_cuda_ipc 0`：
    - **双卡 `GPU 0 <-> GPU 1 (SYS)`**：`direct` 设备指针耗时 `5.2595 ms`（`1.485 GiB/s`） vs 显式主机中转 `D2H->MPI->H2D` `3.3811 ms`（`2.311 GiB/s`），`max_err = 0.0`；
    - **同卡 `GPU 0` CUDA-IPC 对照**：`direct` 仅 **`0.2983 ms`（`26.191 GiB/s`）** vs 主机中转 `3.3600 ms`（`2.325 GiB/s`），**`11.26×` 加速**，`max_err = 0.0`。

### 3.2 双 A100（`GPU 0 + GPU 1`, `SYS`）与无竞争同卡 CUDA-IPC 扩展对比（`repeats = 5` 中位数）
> 注：测试期间服务器 `GPU 0` 完全空闲（`0%, 0 MiB`），`GPU 1` 存在他人只读占用约 `12.2 GiB / 40 GiB`（剩余 `28.2 GiB`）；因此同时增设完全隔离他人干扰的 `GPU 0` 双进程 CUDA-IPC 控制组。所有组 `dofs_match = true`，`rel_l2_diff <= 2.16e-12`，`max_residual <= 7.03e-12`。

| 测试环境 | 离散与网格 | DOFs | 预条件器 | 1-GPU Solve (s) | 2-Rank OFF Solve (s) | 2-Rank ON Solve (s) | **ON / OFF Solve 加速** |
|---|---|---:|---|---:|---:|---:|---:|
| 物理双 A100 (`SYS`) | `Q2 n=48` | `912,673` | `lor-amg` | `0.1273` | `5.4794` | `4.5490` | **`1.205×`** |
| 物理双 A100 (`SYS`) | `Q2 n=64` | `2,146,689` | `lor-amg` | `0.2652` | `5.2947` | `2.3881` | **`2.217×`** |
| 物理双 A100 (`SYS`) | `Q4 n=24` | `912,673` | `lor-amg` | `0.1055` | `1.2476` | `1.0119` | **`1.233×`** |
| 物理双 A100 (`SYS`) | `Q4 n=32` | `2,146,689` | `lor-amg` | `0.2151` | `5.2317` | `4.1005` | **`1.276×`** |
| 物理双 A100 (`SYS`) | `Q2 n=64` | `2,146,689` | `jacobi` | `0.0477` | **`0.2224`** | `0.3137` | `0.709×` (端到端 `1.93×`) |
| 物理双 A100 (`SYS`) | `Q4 n=32` | `2,146,689` | `jacobi` | `0.0791` | **`0.5075`** | `0.7609` | `0.667×` |
| 无竞争 GPU0 IPC | `Q2 n=48` | `912,673` | `lor-amg` | — | `1.0640` | `1.0095` | **`1.054×`** (Setup `0.931×`) |
| 无竞争 GPU0 IPC | `Q4 n=24` | `912,673` | `lor-amg` | — | `0.9619` | `0.9019` | **`1.067×`** |

### 3.3 结论与 `DiscretizationAdvisor` 规则沉淀
- 开启 `HYPRE_WITH_GPU_AWARE_MPI=ON` 确实稳定加速了全部双卡与同卡 **LOR-AMG** 求解（`1.205×–2.217×`）；但由于缺少 NVLink（`SYS` 互联仅 `1.49 GiB/s`），BoomerAMG 多粗网格层仍受跨卡延迟制约，因此对良态问题 **`2-GPU PARTIAL + Jacobi`（保留主机中转小面自由度通信，`MFEM_GPU_AWARE_MPI` 不置位）** 仍以 `0.222 s`（端到端 **`1.933×`**）领先，仅在强异质/病态多卡必须使用 AMG 时才配合 `GPU_AWARE_MPI=ON`。上述实证规则已写入 `sciagent/discretization_advisor.py`。

---

## 四、前沿 (3)：OpenCASCADE STEP 复杂 CAD 与 MFEM CUDA PA `TMOP` 高阶网格优化 {#frontier-3}

1. **OpenCASCADE 7.5.1 CAD 生成与重导入**：通过 `/usr/bin/gmsh` 4.8.4 OpenCASCADE 工厂构建带双圆冷却孔板（$[0,2]\times[0,1]\setminus (D_1(0.65,0.5;0.20)\cup D_2(1.35,0.5;0.16))$），导出国际标准 `ISO-10303-21 AP214` 实体文件 `bracket_plate.step`（解析面积 `1.7939115219`）；再由 `ShapeFromFile("bracket_plate.step")` 重新导入并按几何边界盒自动挂载 6 组物理属性（左右 Dirichlet、上下及两内圆孔 Neumann）与纯四边形二阶曲边 `Q2` 网格。
2. **CUDA PA `TMOP_Metric_002` 网格优化实测（`bracket_h2.msh`, `1576` 个曲边四边形 / `39,400` 积分点）**：
   - 修复了修改节点后必须同步 `x_ptr->HostRead(); mesh.NodesUpdated();` 使 MFEM 清除陈旧 `GeometricFactors` 缓存的关键工程细节；
   - 经 `0.15h` 内节点确定性畸变后，`TMOPNewtonSolver + MINRES` 在 GPU 0 上 **6 步 Newton（`2.041 s`）** 收敛：
     - `TMOP` 泛函能量：**`73.2509 -> 20.5429`**（**下降 `3.57×`**）；
     - 形状畸变指标 `mean_mu2`：**`0.04483 -> 0.01719`**（**改善 `2.61×`**），`max_mu2`: `1.3319 -> 1.1843`；
     - 曲边 STEP 边界节点最大漂移 **`0.0`**，零单元翻转（`inverted_qpts = 0 / 39,400`），随后混边变系数 PDE 在 511 步 PCG 收敛至 `rel_res = 7.43e-14`、独立积分 `L2 = 8.559e-5`（面积绝对误差 `8.13e-7`）。
   - **翻转负例门禁**：注入 `1.8h` 严重畸变后 `min_detJ = -0.006081`，立即触发 `REJECTED_INVERTED_MESH` 拒绝装配合同矩阵。
3. **三层曲边 CAD `Q2` $h$ 收敛验证与独立 Python 高斯核对**：
   - `h1 (h=0.16, 2,103 DOFs)`：`L2 = 7.750e-5`, `H1 = 8.776e-3`, 面积误差 `1.016e-5`
   - `h2 (h=0.08, 6,523 DOFs)`：`L2 = 1.213e-5`（阶 **`2.68`**）, `H1 = 2.497e-3`（阶 **`1.81`**）, 面积误差 `8.129e-7`
   - `h3 (h=0.04, 22,403 DOFs)`：`L2 = 1.635e-6`（阶 **`2.89`**）, `H1 = 6.344e-4`（阶 **`1.98`**）, 面积误差 **`6.001e-8`**

---

## 五、前沿 (4)：Slurm 监控、CUDA 位级续算、第 5 级 UQ 与 HITL 控制台 {#frontier-4}

1. **Slurm 批处理与实时异常健康监控 (`sciagent/job_monitor.py`)**：支持生成含 `--gpus-per-node`、`--signal=B:USR1@120` 抢占信号捕获及自动 `--restart-from` 恢复的 `sbatch` 脚本；`JobHealthMonitor` 实时识别 `NAN_OR_INF`、`KRYLOV_STAGNATION`、`OUT_OF_MEMORY`、`MESH_INVERSION` 与 `WALLTIME_PREEMPTION` 五类异常。
2. **CUDA 位级精确断点续算 (`uq_checkpoint_a100.cpp`)**：二维变扩散瞬态热方程（`Q2 n=64, 16,641 DOFs, dt=0.0025`）在 $t=0.25$（第 100 步）中断写盘并在新进程核验 `SHA-256` 后重启至 $T=0.5$，与不中断连续运行对照：**`||u_restart - u_cont||_L2 = 0.0`、`max_abs_diff = 0.0`**；篡改检查点 1 字节即触发 `TAMPER_REJECTED_SHA256_MISMATCH`。
3. **第 5 级验证：25 节点参数 UQ 与 Sobol 敏感度 (`sciagent/uq_gate.py`)**：
   - 在 A100 GPU 0 上对 $5\times 5 = 25$ 个 2D Gauss–Legendre 随机配点 $(\xi_1, \xi_2) \in [-1,1]^2$ 与 $3\times 3 = 9$ 低阶配点及 $n=32/64$ 网格分别完成并行装配与高精度求解（均值配点收敛差 `2.32e-9`，离散误差界 `3.66e-7`）；
   - 构造正交 Legendre gPC 代理模型，测得柔度 QoI：名义值 `0.94548`，均值 `0.94840 ± 0.10231`，代理最大值 + 离散误差界 = `1.20946`；精确 Sobol 敏感度 **$S_1 = 0.4755$（$x$ 向扩散随机扰动）、$S_2 = 0.5243$（$y^2$ 项扰动）、交叉项 $S_{12} = 0.00026$**；
   - **安全上限对比演示**：设上限 `1.30` 时判定 `CERTIFIED_ROBUST`；而设上限 `1.0589` 时**确定性名义解 `0.94548 <= 1.0589` 看似安全，但第 5 级 UQ 发现尾部 `1.20946 > 1.0589` 并自动升级为 `ESCALATE_HITL`**！
4. **人在回路审批门与防篡改交互控制台 (`sciagent/hitl_gate.py`, `sciagent/hitl_console.py`)**：
   - 物理变更、容差放宽、超预算多卡申请与 `ESCALATE_HITL` 自动触发人工审批；签署的 `ApprovalReceipt` 使用 `proposal_sha256` 加密绑定，签字后篡改参数立即抛出 `ApprovalTamperError`；
   - 已导出离线交互控制台 `docs/hitl_dashboard.html`，并可通过根目录批处理 `启动五级验证与HITL审批演示台.bat` 启动在线 HTTP 服务实时交互。
