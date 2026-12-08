# Windows 上的 MFEM Example 1 可复现基线

固定单位正方形、−Δu = 1、Q1 四边形、四边零 Dirichlet 和 CPU 部分装配。用 8、16、32 层做资格检查，128×128 层做同网格官方对照。负例将顶边界改成 0.125，每层都必须求解收敛、内点残差达标、被原题的边界验收拒绝。官方比对的最大逐点差上限为 5e-8。

## 环境

使用原生 Windows Python 3.10 或更新版和 MSYS2 UCRT64 预编译包。在 MSYS2 的 UCRT64 终端安装依赖。当前机器的 MSYS2 目录为 `D:\mfem-local-tools\msys64`。

```bash
pacman -S --needed mingw-w64-ucrt-x86_64-mfem mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
```

Windows Python 安装用来绘制报告的依赖。

```powershell
python -m pip install numpy matplotlib
```

## 一条命令跑完整实验

在 `project1` 根目录的 PowerShell 运行。输出目录需为新目录。编译暂存在 MSYS2 安装目录旁的 ASCII 路径中，输出可包含中文和空格。换用其他安装路径时调整 `--msys2-root`，也可以用 `--work-root` 指定 ASCII 构建路径。

```powershell
python .\experiments\mfem_ex1_local\run.py --msys2-root 'D:\mfem-local-tools\msys64' --official-source 'D:\新建文件夹 (10)\mfem\examples\ex1.cpp' --output .\runs\mfem-ex1-windows-fresh
```

输出包含 `results.json`、`demo/demo-summary.md`、对照图、冻结题目、生成源码、官方源码、网格、场、日志和 `SHA256SUMS`。环境与包版本记录在 `toolchain.json`。候选求解和验收的记录先落盘，然后才读取官方源码，按锁定的 SHA-256 核对官方文件。

## 归档复核和复跑

把完整结果目录拷贝到另一台 Windows。在匹配的 UCRT64、Python 环境下，可以离线复核哈希和解场，或用归档中的脚本重跑。切换到归档目录执行：

```powershell
python .\replay\report.py .
python .\replay\run.py --problem .\problem.md --official-source .\official-ex1.cpp --msys2-root 'C:\msys64' --output ..\mfem-ex1-reproduced
```

复跑验收比较相同的边界、内点残差和官方场差门槛。进程计时、路径和平台信息随机器变化，原归档的哈希用于校验归档文件本身。


## 参数化矩形与自动选网格

`select_mesh.py` 读取 `cases/` 里的 Markdown 题目。JSON 中的 `domain` 依次为 `[xmin, xmax, ymin, ymax]`，`diffusion` 是正常数，`source` 是常源项（可以为零），`dirichlet` 对应下、右、上、左四条边。`target_l2` 是绝对 L2 目标。使用 Q1、CPU 和固定的 8、16、32、64、128 网格序列。

```powershell
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\rectangle_2x1.md --output .\runs\rectangle-poisson-2x1-fresh
```

边界常值施加到各开边的顶点。四个共享角点各只有一个 Q1 自由度，取相邻边值的算术平均，独立验收时分别检查开边和角点。不同常值边界的角点会影响误差下降速度。

在细网格上用 2×2 Gauss 积分重算粗细两个 Q1 场的绝对 L2 差，选择差值达标的最粗网格。128×128 是最后的比较层，因缺少 256×256 比较层，本预算内可判定的候选网格到 64×64。四个相邻网格差均未达到目标时，结果标记为 `target_unresolved_within_grid_budget`，退出码为 2。相邻场差是网格误差估计，连续真误差上界需要单独的证据。

每个网格的导出文件都按原题独立检查坐标、连接、边界标签、边界值和内点离散残差。残差相对独立构造的约束后右端归一化，零右端使用绝对残差。每题都另跑错源项、错边界和错域三个仍然收敛的负例。归档包含所选网格、相邻网格差、原题、生成源码、实际网格、场、各例裁决和 SHA-256 清单。`run.py` 继续提供原 Example 1 的官方同网格对照。



## 制造解与真实 L2 误差

同一个 `select_mesh.py` 入口也接受制造解题。保留 `domain`、`diffusion` 和 `target_l2`；用 `exact_solution` 取代手填的 `source` 和 `dirichlet`。表达式使用 `x`、`y`、实数常量、`pi`、`e`、`+ - * / **` 和 `sin cos exp sqrt log`。表达式应在整个矩形上光滑且为实数。需要在 Windows Python 环境中安装 SymPy，普通常源项题可继续使用原输入格式。

```powershell
python -m pip install sympy
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\mms_trigonometric.md --output .\runs\rectangle-mms-trig-fresh
```

常系数制造解用符号求导生成 `f = -a*(u_xx + u_yy)`。四边使用解析解的迹作为 Dirichlet 数据，顶点直接验证。冻结规格中保存各条边和源项的表达式，独立验收器用 NumPy 重算载荷积分和约束后的残差。错源项、错边界与错域分别在残差、边界和几何检查被拒绝。

制造解运行依序解五张网格。对每个 Q1 解，在加倍细分的**积分网格**上用 8×8 Gauss 积分求 `||u_h-u_exact||_L2`。加倍细分只用于积分。第一个真实误差达到目标的求解网格被选中，包括 128×128。观测阶为 `log2(e_previous/e_current)`。首层以及误差恰为零而无法形成有效比值的情况，观测阶记为 `null`。

`results.json` 的 `error_measure` 区分 `true_l2` 和 `adjacent_grid_l2_estimate`。每层出具真实误差与观测阶，或沿用普通题的相邻网格差表。



## 第 1 阶段：空间变系数 Poisson

`diffusion` 可以给正数，也可以给关于 `x`、`y` 的表达式。`source` 同样接受数值或表达式。显式源项题仍用 `dirichlet` 提供四条边的常值，按相邻网格差估计选网格。制造解题从 `exact_solution` 生成四条边的解析迹，按真实 L2 误差选网格。

制造解的源项按乘积法则计算 `f = -a*(u_xx + u_yy) - a_x*u_x - a_y*u_y`。MFEM 用 15 阶方形积分规则离散变系数刚度和函数载荷。验收器读取导出的网格和解场，用原规格和独立的 10×10 Gauss 积分重新构造逐单元刚度、载荷以及约束后的内点残差。两个路径都检查积分点上的扩散值，输入仍需保证整个矩形上扩散为正。

从项目根目录执行下列命令，输出目录需为新目录。

```powershell
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\var_polynomial.md --output .\runs\variable-poisson-fresh
```

另外两题是 `var_trigonometric.md` 和 `var_explicit_source.md`。变系数题增加了保持原右端和边界、只修改求解器扩散系数的负例。每次运行保存原题、符号表达式、生成源码、网格、解场、独立裁决和 SHA-256 清单。将整份归档拷贝到另一台配置匹配的 Windows 后，可在归档目录执行：

```powershell
python .\replay\select_mesh.py --msys2-root 'C:\msys64' --problem .\problem.md --output ..\variable-poisson-reproduced
```
## 第 2 阶段：Dirichlet、Neumann 与 Robin 边界

在 Markdown 中用 `boundary` 精确指定 `bottom`、`right`、`top`、`left` 四条边。每条边的 `type` 为 `dirichlet`、`neumann` 或 `robin`。Robin 另外给出非负 `beta`，支持常数和空间表达式。给出 `exact_solution` 时由程序推导源项和各边数据。在显式模式中给出 `source`，并为每条边填写 `value`。仍使用 `target_l2` 指定场误差目标，并用 `target_boundary_l2` 指定每条自然边的绝对 L2 残差上限。

令 `n` 为外法向。Neumann 数据为 `g_N = a grad(u) · n`，Robin 数据为 `g_R = a grad(u) · n + beta*u`。弱形式左端加入 `∫ beta*u*v`，右端加入 `∫ g_N*v` 或 `∫ g_R*v`。验收器在几何核对后从 Q1 解场独立重算法向通量、Robin 残差和自然边弱残差。网格选择同时要求场误差与强边界残差达标。强通量残差直接使用边内侧单元的一阶导数，报告分别列出场误差与边界误差。

两条 Dirichlet 边共用一个角点自由度，角点值相差超过 `1e-12` 时在编译前拒绝，并报告坐标和值。Dirichlet 与自然边相接时，角点自由度遵从 Dirichlet，Neumann 或 Robin 积分沿对应边计算。重复指定同一条边会报错。旧的 `dirichlet` 输入格式保留原角点约定。

纯 Neumann 在求解前独立检查 `∫_Ω f + ∫_∂Ω g_N = 0`，MFEM 也核对实际组装的右端。兼容时在 CG 中消除常数零空间，导出前将场归一化到区域均值为零。制造解误差也以同一个零均值基准计算。独立验收复查均值和所有自由度的弱残差，包括求解时用于消除零空间的顶点。不相容题退出码为 2，并归档不平衡量与容差。

从项目根目录一条命令复现第 2 阶段。命令先后运行 Dirichlet + Neumann、Dirichlet + Robin、三类混合与纯 Neumann，复查两道非法规格，并在提供 `--baseline` 时比较前 7 道题的网格选择和解场哈希。

```powershell
python .\experiments\mfem_ex1_local\qualify_boundary.py --msys2-root 'D:\mfem-local-tools\msys64' --output .\runs\boundary-stage2-fresh --baseline .\runs\variable-poisson-v1
```

单题也可复跑。对制造解资格算例添加 `--boundary-controls` 可复现其故障注入。

```powershell
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\boundary_mixed.md --output .\runs\boundary-mixed-fresh --boundary-controls
```

每题保存 `results.json`、`summary.md`、原题、生成源码、网格、解场和 `SHA256SUMS`。复制归档后，可以用其中的 `replay/select_mesh.py` 和 `problem.md` 在环境匹配的 Windows 上复跑。整组的裁决写入 `qualification.json`。

### 中文题目和留出参考解

`select_mesh.py` 也接受[固定中文标签的二维矩形扩散题](cases/holdout_variable_mixed.txt)。首行写 `二维矩形扩散`，下方逐行指定范围、扩散系数、源项、各边条件和误差目标。区域坐标按 `xmin, xmax, ymin, ymax` 填写。Neumann 和 Robin 使用外法向，Robin 另写 `beta`。表达式沿用 JSON 入口的语法。缺项、重复字段或缺失 Robin 系数会报错。

下面的流程先记录参考解摘要，再用显式方程和边界数据生成候选。冻结收据保留题目、源码、网格、场和裁决的摘要。独立复核时先核对这些记录和参考解摘要，再解析参考表达式，确认它满足冻结的方程与边界，最后测量已冻结候选场的误差。

```powershell
$casePath = '.\experiments\mfem_ex1_local\cases\holdout_variable_mixed.txt'
$referencePath = '.\experiments\mfem_ex1_local\cases\holdout_variable_mixed.reference.txt'
$record = '.\runs\holdout-text-fresh'
$referenceDigest = (Get-FileHash -Algorithm SHA256 -LiteralPath $referencePath).Hash
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem $casePath --output $record --boundary-controls
python .\experiments\mfem_ex1_local\check_holdout.py freeze $record $referenceDigest "$record.freeze.json"
python .\experiments\mfem_ex1_local\check_holdout.py compare $record "$record.freeze.json" $referencePath "$record.reference.json"
```

显式数据模式的相邻网格差只用于选网格，结果以 `accuracy_evidence: grid_difference_estimate_only` 标示。解析参考解复核是单独的结果文件。两者分别保留，便于发现估计偏低的情况。



## 第 3 阶段：L 形域

L 形输入使用 `geometry: {"type": "l_shape", "cutout": "upper_right_quadrant"}`。从 `domain` 描述的矩形去掉右上四分之一，以线性三角形 P1 离散。边界属性按以下顺序分配。两条凹口边的外法向都指向被挖掉的象限。

| 属性 | `boundary` 键 | 位置 | 外法向 |
|---:|---|---|---|
| 1 | `bottom` | 底边 | \((0,-1)\) |
| 2 | `right_lower` | 右外边下半段 | \((1,0)\) |
| 3 | `notch_horizontal` | 凹口水平边 | \((0,1)\) |
| 4 | `notch_vertical` | 凹口竖直边 | \((1,0)\) |
| 5 | `top_left` | 顶边左半段 | \((0,1)\) |
| 6 | `left` | 左边 | \((-1,0)\) |

用 `exact_solution` 给定制造解，每条边声明 `dirichlet`、`neumann` 或 `robin`。Robin 边给定非负 `beta`，至少一条边使用 Dirichlet。凹角处共享一个 P1 顶点。自然边分别沿各自边的外法向积分，法向在角点处按所属边定义。

验收器读取 MFEM 写出的网格，独立检查面积、包围盒、边长、标签、外法向和六个角点，包括 270° 凹角。每一对相邻网格都核验粗边对应两条细边，以确认网格族嵌套。验收器重新积分三角形刚度、体载荷、自然边项和真实 L2 误差，在同一层检查 Dirichlet、Neumann、Robin 与内点残差。当前光滑制造解用于验证二阶场误差。一般凹角解的收敛阶还取决于解的正则性与边界条件。

从项目根目录执行以下命令，同时复现五层正例和四类网格故障。

```powershell
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\l_shape_mixed.md --output .\runs\l-shape-fresh --geometry-controls
```

故障分别平移域、反转凹口、交换两个凹口边标签、给 16 级请求提供 8 级网格。负例先由 MFEM 求解，再按冻结规格验几何。归档保存所有输入、生成源码、导出的网格和解场、裁决、报告与 SHA-256 清单。可从归档目录用 `replay/select_mesh.py` 和 `problem.md` 复跑，复现故障时一并传入 `--geometry-controls`。



## 第 3 阶段：圆盘与曲边混合边界

圆盘输入使用 `geometry: {"type": "disk", "center": [cx, cy], "radius": R}`。四个 `boundary` 键按逆时针分别为 `northeast`、`northwest`、`southwest`、`southeast`，属性为 1 到 4。每个圆弧可指定 Dirichlet、Neumann 或 Robin，Robin 弧给出非负 `beta`。制造解由 `exact_solution` 给出，当前圆盘入口至少需要一条 Dirichlet 弧。

保持 P1 解空间，用 P2 等参几何映射表示弯曲网格。边界端点与二次中点在精确圆周上。制造右端使用外向径向单位向量，验收器从导出的曲边切线独立求外法向，并从物理 Jacobian 重算 \(a\nabla u_h\cdot n_h\)。Neumann 和 Robin 的边界载荷、Robin 的边界质量项、验收器的通量与边界残差都使用曲边积分权重。

验收归档分别记录二次曲边域上的误差、径向偏差和提升到精确圆盘上的真实 L2 误差。提升仅改动与圆弧相邻的单元，把二次曲边沿径向投影到精确圆周，保持其另外两边固定，并独立核对提升后的面积。网格按精确圆盘上的 L2 误差及各自然弧的强残差选取。

```powershell
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\disk_mixed.md --output .\runs\disk-fresh --geometry-controls
```

这条命令复现五层圆盘网格和三类故障，包括半径增大 5%、反转 Neumann 右端所用法向以及互换两个曲边属性。每级生成源码、曲边网格、解场、裁决和 SHA-256 清单都随归档保存。复制归档后，可用 `replay/select_mesh.py` 和 `problem.md` 复跑。


## 第 3 阶段：带圆孔矩形，全 Dirichlet

`domain` 定义外矩形，`geometry` 使用 `type: perforated_rectangle`，并填写圆孔 `center` 和 `radius`。必须给定在圆孔内部也有定义的 `exact_solution`。本阶段的入口要求八组全 Dirichlet。属性 1–4 属于孔边，按从孔心射向外矩形角点的四个角区依次分为右、上、左、下。属性 5–8 属于矩形外边，按同样的顺序编号。

以二次曲边表示孔边，解空间为三角形 P1。五层逻辑网格为 16、32、64、128、256，分别核对相邻层的嵌套关系。独立验收从曲边切线计算外法向，并验证孔边法向朝向孔心。真实 L2 积分把近似孔边提升至精确圆周，仅对矩形扣除圆孔后的区域积分。另用有符号边界积分检查面积，并分别记录内外边界的长度之和及理论周长。

```powershell
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\hole_dirichlet.md --output .\runs\hole-dirichlet-fresh --geometry-controls
```

归档的几何故障包括缺孔、错误孔半径、孔心平移、内外属性互换、孔边角区错贴和网格级别不一致。全 Dirichlet 也测试验收路径中的孔边法向反转与把矩形面积误当作带孔区域面积。孔边通量及 Robin 验收属于随后的小阶段。

### 带圆孔矩形，外边 Dirichlet、孔边自然条件

外边四组仍要求 Dirichlet。孔边可指定 `neumann`，也可指定带非负 `beta`（数值或表达式）的 `robin`。制造解使用指向孔心的单位径向法向推导 `g_N=a grad(u)·n`，并令 `g_R=g_N+beta*u`。实际装配分别导出四段孔弧的载荷向量。验收程序用归档曲边的切线、物理 Jacobian 和独立求积重新计算曲边载荷、法向通量、Robin 质量项与边界残差。每个 `verdict.json` 记录原生载荷积分、独立积分及相对向量误差。

```powershell
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\hole_neumann.md --output .\runs\hole-neumann-fresh --geometry-controls
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\hole_robin.md --output .\runs\hole-robin-fresh --geometry-controls
```

Neumann 验收题的左右孔弧载荷积分异号。反转制造解法向与独立翻转 Neumann 右端符号具有相同的离散效应。Robin 故障分别改动刚度中的系数、右端的法向通量、左端的质量项符号和孔边标签。

### 带圆孔矩形，内外混合边界

`hole_mixed.md` 在外矩形左、下边施加 Dirichlet，右边施加 Neumann，顶边施加 Robin。孔边的左、下两个相邻属性组成一个连续 Dirichlet 扇段，右扇段为 Neumann，上扇段为 Robin。两条外 Dirichlet 边提供正长度的本质约束。外边数据用矩形各边外法向推导，孔边数据用朝向孔心的法向推导。

验收器从网格连接重建两个组件，逐个核对四个外矩形角点和四个孔边属性分界点。每层 `verdict.json` 分别列出 `outer` 和 `hole` 的 Dirichlet 误差、Neumann 通量残差、Robin 残差和实际装配载荷。角度分段采用从孔心指向外矩形角点的射线。

```powershell
python .\experiments\mfem_ex1_local\select_mesh.py --msys2-root 'D:\mfem-local-tools\msys64' --problem .\experiments\mfem_ex1_local\cases\hole_mixed.md --output .\runs\hole-mixed-fresh --geometry-controls
```

## 第 4 阶段：矩形 Dirichlet AMR

使用单位正方形、常扩散系数、局部高斯峰制造解和 Q1 四边形。单元指标的平方由体积残差乘单元尺度平方、以及内侧面法向通量跳跃乘面尺度组成。按指标从大到小选覆盖一半总指标的最短前缀，单轮主动标记最多四分之一；MFEM 另外补齐 2:1 闭包。制造解只用于给定边界、提供已知源项及独立校准。标记函数的输入只有当前网格的指标数组。

独立验收由导出单元重建悬挂点约束，并将逐单元重算的残差限制到真自由度。逐轮核对标记与闭包、粗解插值、边界属性和边界分割。真实 L2 验收使用独立求积。资格实验按固定轮数采集轨迹，在轨迹中选首次达标层；超出自由度预算的试算层会归档并排除在资格外。

```powershell
python .\experiments\mfem_ex1_local\run_amr.py --msys2-root 'D:\mfem-local-tools\msys64' --output .\runs\amr-rectangle-fresh --controls
```

归档记录每级单元指标、局部真实误差、标记、曲线数据、原生加密与解传递时间、装配和求解时间，以及端到端用时。使用归档中的 `replay/run_amr.py` 可复跑同一实验。当前基线的边界为直边 Dirichlet；下一步扩展到矩形混合边界。

### 矩形混合边界 AMR

`--mixed` 使用左、下 Dirichlet，右 Neumann，上 Robin（beta=0.8），扩散系数为 `1+0.3*x+0.2*y`。在靠近右上角的光滑制造解下，验收器逐轮独立重算非协调弱残差、悬挂点、边界同步及两条自然边残差。

单元指标平方将 `h^2 ||f+div(a grad u_h)||^2`、内侧面按面尺度加权的变系数通量跳跃和自然边的 `h ||g-a grad(u_h)·n-beta*u_h||^2` 相加。Neumann 的 beta 为零。标记器对同一个指标总量使用原有的 Dörfler 阈值和主动标记比例上限。独立核对使用有符号残差矩及另一组边界积分点。`boundary_marking.json` 记录逐轮分别移除 Neumann 和 Robin 项时标记集合的变化，以及自然边被标记的单元数。

```powershell
python .\experiments\mfem_ex1_local\run_amr.py --mixed --controls --msys2-root 'D:\mfem-local-tools\msys64' --output .\runs\amr-mixed-fresh
```

资格实验记录固定轮数以核对标记和指标，按真实 L2 误差目标及每条自然边 0.35 的 L2 残差上限，比较两条序列首次达标的自由度及累计端到端耗时。

### L 形域 Dirichlet AMR

`--l-shape` 在单位正方形中挖去右上象限，用 Q1 四边形及凹角处的光滑局部峰值制造解。选定的制造解用于校准局部峰值的加密轨迹；几何本身的奇异解属于另一类验证。

每轮独立重建叶单元覆盖与边界环，检查面积 0.75、六条边长度和属性、凹角内角 270°、挖空象限以及边界与叶单元的同步分割。每层的 `hanging_constraints.dat` 记录悬挂点、两个主点和插值权重。体积残差、相邻单元通量跳跃、Dörfler 标记和 2:1 闭包沿用矩形实现。验收器独立检查转移值和约束后残差。

```powershell
python .\experiments\mfem_ex1_local\run_amr.py --l-shape --controls --msys2-root 'D:\mfem-local-tools\msys64' --output .\runs\amr-l-fresh
```

八类负例通过修改已求解算例导出的几何、边界、约束、转移场或指标证据，验证独立验收器拒绝损坏的结果。

### L 形域混合边界 AMR

`--l-mixed` 运行固定资格算例。凹口竖边（属性 4）为 Neumann，横边（属性 3）为 Robin，其余四边为 Dirichlet。扩散系数为 `1+0.3*x+0.2*y`。两个凹口边的外法向分别为 `(+1,0)` 和 `(0,+1)`，都朝向挖空象限。独立验收逐轮检查 L 形覆盖、凹角、边界同步、粗解插值、悬挂节点及变系数约束残差。

```powershell
python .\experiments\mfem_ex1_local\run_amr.py --l-mixed --controls --msys2-root 'D:\mfem-local-tools\msys64' --output .\runs\amr-l-mixed-fresh
```

`boundary_marking.json` 保存自然边逐项移除的标记变化与故障裁决，`results.json` 保存真实误差、自然边残差和等目标成本对照。
