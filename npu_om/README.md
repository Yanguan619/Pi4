# π⁴ 昇腾 310P OM 适配（npu_om）

把 π⁴ 的**稠密几何主干**编译成 Ascend 离线模型（`.om`），在 310P7 RC 上用 ACL 直接执行；
CPU 侧只保留轻量胶水（位置编码、时间门、位姿 SVD、度量尺度）。本目录是
[docs/npu-ada/archive](../docs/npu-ada/archive/) 里那份适配记录的代码化复现。

## 0. 现状摘要（先读这一段）

**能做与已做**：几何主干（编码器 → 16×(帧内+全局) → 读出 → 逐帧点图头）与细化里的
20 个稀疏卷积全部编译成 `.om` 在板上执行，ACL 直跑，无自定义算子；8 视角 512×288 单店前向
**108.61 s**（v038 记录 80.442 s，1.35×）。

**精度（与纯 CPU 参考比）**：位姿 6.5e-3、置信度 1.5e-2、度量尺度 2.1e-2、点图 6.8e-2（8 视角）；
单视角点图 2.0e-1 —— 偏差随视角减少而放大。逐阶段校验见 §5，全链路见 §12。

**已排除的怀疑方向**：把细化 GEMM 从 fp16 改成 fp32，四个输出**逐位相同**（§14）——
稀疏 GEMM 精度不是误差来源，别再从那里入手。

**未验证**：1920×1088（文档记录的三个编译坑）、运动/跟踪分支、池化/上采样只有源码语义 + 双实现校验
（无库对拍）、几何路径真 fp32（唯一还没排除的变量，成本高未做）、PCK AUC（缺冻结数据与评分器）。

## 1. 图划分

上游 `Pi4.forward` 的执行流是：编码器 → 16 轮（帧内注意力 + 跨帧全局注意力）→ 读出 →
逐帧点图头 → 3 轮稀疏细化。按"一次 ATC 只走一种输入形态"的原则切成 5 类静态图：

| 图 | 输入 | 输出 | ATC 精度模式 | 备注 |
| --- | --- | --- | --- | --- |
| `encoder_t{T}_{H}x{W}_acfp16` | `images` (T,3,H,W) fp32 | `tokens` (T,P,1024) fp32 | `must_keep_origin_dtype` | 图内 GEMM 转 fp16、残差 fp32；P = H/16·W/16 |
| `frame_t{T}_..._acfp16` | `features` (T,5+P,1024) fp32, `positions` (T,5+P,2) int64, `gates` (3,T,1,1024) fp32 | 同输入 | `must_keep_origin_dtype` | 16 步复用同一张图，时间门走图输入 |
| `global_t{T}_..._acfp16` | `features` (1,T·(5+P),1024) fp32, `gates` (3,1,1,1024) fp32 | 同输入 | `must_keep_origin_dtype` | 形状随帧数变化，按 T 各编一份 |
| `readout_t{T}_..._acfp16` | `features`, `positions` | 同输入 | `must_keep_origin_dtype` | |
| `point_{H}x{W}` | `tokens` (1,P,1024) fp32 | `rays` (1,H,W,2)、`log_depth`、`logits`、`feature` (1,1026,H/16,W/16) fp32 | `allow_fp32_to_fp16` | 逐帧调用；FP32 图在 310P 上必须放宽精度模式，否则选核失败 |

设计取舍：

* **不导出整个解码器**。整图 tracing 会在主机上真的算 16 轮全局注意力（T=13 时 7553 token），
  既慢又没有收益；逐 Block 出图后，时间门从"每步一张图"变成"图输入"，形状固定、可复用。
* **注意力显式展开**。`F.scaled_dot_product_attention` 在 310P 上会抛
  `can not cast format when output is input`（`ERR01007`），见
  [sdpa_patch.py](common/sdpa_patch.py)：沿 Q 每 256 token 分块，scores/softmax 用 FP32，
  概率转回 value 的 dtype 再乘 V，保留全局注意力范围。
* **权重不进图**。只有 encoder/decoder/point head 的参数被折叠成常量，稀疏细化与运动分支
  的权重不导出（那条路径不在本批）。

## 2. 环境（这块板实测）

| 项目 | 值 |
| --- | --- |
| 板卡 | Ascend 310P7 RC，openEuler 22.03，aarch64，21 GB DDR |
| 容器镜像 | `om-310p:cann9.1.0`（Ubuntu 24.04 / Python 3.11.10 / CANN 9.0.T3 / torch 2.9.0+cpu / torch_npu 2.9.0.post2.dev / onnx 1.14 / onnxruntime 1.16） |
| ATC SoC | `Ascend310P1`（`Ascend310P3` 同样能编；`Ascend310P7` 不是合法值） |

容器必须按"能跑的那个容器"的配方起，否则 ACL 初始化会**静默挂死**（进程卡在
`hrtimer_nanosleep`，没有报错）：

```bash
docker run -d --name pi4om --privileged --net=host \
  --device=/dev/davinci0 --device=/dev/davinci_manager \
  --device=/dev/ascend_manager --device=/dev/user_config \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /var/slogd:/var/slogd -v /etc/slog.conf:/etc/slog.conf:ro \
  -v /etc/hdcBasic.cfg:/etc/hdcBasic.cfg:ro -v /etc/sys_version.conf:/etc/sys_version.conf:ro \
  -v /var/dmp_daemon:/var/dmp_daemon \
  -v /usr/lib64/libmmpa.so:/usr/lib64/libmmpa.so:ro \
  -v /usr/lib64/libyaml-0.so.2.0.9:/usr/lib64/libyaml-0.so.2:ro \
  -v /data/pi4om:/work -w /work om-310p:cann9.1.0 sleep infinity
```

两个与文档记录一致的坑：

* `PYTHONPATH` **只能追加**。覆盖掉 CANN 的条目后 ATC 会报
  `Environment_Error_Import_Python_Module_Failed(EC0010): No module named 'tbe'`，
  随后是 `tbe-custom op store adapter` 一连串失败。
* 镜像里 torch 默认 autoload `torch_npu`；设备节点缺失时导入会挂死。
  本目录的 `env.sh` 固定 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`，OM 路径不需要 torch_npu。

## 3. 用法

```bash
# 0) 容器内环境
source /work/env.sh

# 1) 编一张图（导出 + ATC）
bash /work/atc/build_encoder.sh
bash /work/atc/build_geometry.sh          # 帧内 / 全局 / 读出 / 点图头
ONLY=point SKIP_EXPORT=1 bash /work/atc/build_geometry.sh   # 只重编点图头

# 2) 换真权重全量重编 + 数值校验
WEIGHTS=/work/weights/pi4_geom.safetensors bash /work/atc/rebuild_all.sh

# 3) 单独跑校验
python3 npu_om/validate/compare_geometry.py \
  --weights /work/weights/pi4_geom.safetensors --om-dir /work/om --frames 1
```

不传 `--weights` 时 `load_model` 会随机初始化一份权重（`sanitize_random_init` 会修掉
`torch.empty` 造成的 NaN/inf），只用于验证图结构与 ACL 契约，不代表精度。

## 4. 运行时

[geometry_om.py](runtime/geometry_om.py) 是 OM 侧的执行器：编码 → 16 轮（帧内 + 全局）→ 读出 →
逐帧点图头，张量以 numpy 跨 host/device，`[acl_models.py](runtime/acl_models.py)` 负责
session 生命周期与 context 隔离（同进程混用 torch_npu 时需要）。

## 5. 已验证结果

真权重（SHA-256 `fefacac1…b5a0e69`，与 v038 记录一致）、512×288、单帧输入，
OM 与 CPU torch 参考（同一份权重，fp32）对拍：

单机位（T=1）与八机位（T=8，对应 v038 里 23 家 8 机位店的形状）各跑一遍，
两组的偏差在同一量级，说明切分与编译没有随帧数漂移：

| 阶段 | acfp16 T=1（文档口径） | fp32+allow T=1 | acfp16 T=8 |
| --- | ---: | ---: | ---: |
| encoder | 4.31e-03 | 4.37e-03 | 4.23e-03 |
| decoder（16 × frame/global + readout） | 7.90e-03 | 7.86e-03 | 8.03e-03 |
| camera_pose | 6.35e-04 | 6.32e-04 | 7.99e-04 |
| metric_scale | 4.74e-03 | 4.86e-03 | 1.73e-03 |
| point/rays | 3.82e-04 | 3.69e-04 | 1.03e-03 |
| point/log_depth | 1.30e-02 | 1.34e-02 | 3.74e-02 |
| point/logits | 1.78e-03 | 1.76e-03 | 1.52e-03 |
| point/feature | 7.89e-03 | 7.85e-03 | 8.11e-03 |

两种口径的数字在噪声范围内一致——因为 ATC 的 `allow_fp32_to_fp16` 本来就把 cube 换成
fp16，`must_keep_origin_dtype` + 显式 Cast 只是把这件事实写在图里。T=8 的 acfp16 图表
尚未编译（只需 `FRAMES=8 DTYPE=acfp16 bash atc/build_encoder.sh`），上表 T=8 列来自
等价的 fp32+allow 产物。

原始报告：[validation_t1.json](reports/validation_t1.json) · [validation_t8.json](reports/validation_t8.json)。

八机位的 global block 是这条链路上唯一的形状歧义点（`(1, T·581, 1024)`，T=8 时 4648 token，
4616 个 Q 分块 = 19 块），它在板上的编译产物 25 MiB，与单机位同尺寸——
说明 ATC 把分块注意力展开成静态子图后没有随 T 膨胀。

结论：几何主干在 OM 上与 CPU 参考的偏差在 fp16 cube 的预期量级（1e-3~1e-2），
位姿（经 SVD）甚至更好（6e-4）。复现命令：

```bash
# 单机位
python3 npu_om/validate/compare_geometry.py \
  --weights /work/weights/pi4_geom.safetensors --om-dir /work/om \
  --tag fp32 --frames 1 --height 288 --width 512
# 八机位
python3 npu_om/validate/compare_geometry.py \
  --weights /work/weights/pi4_geom.safetensors --om-dir /work/om \
  --tag fp32 --frames 8 --height 288 --width 512
# 两者都输出 GEOMETRY_OM_PASS
```

板上产物（`/work/om`，512×288）：

| 图 | 文件 | 大小 |
| --- | --- | ---: |
| encoder (T=1 / T=8) | `encoder_t{1,8}_288x512_fp32.om` | 449 MiB |
| frame block (T=1 / T=8) | `frame_t{1,8}_288x512_fp32.om` | 25 MiB |
| global block (T=1 / T=8) | `global_t{1,8}_288x512_fp32.om` | 25 MiB |
| readout (T=1 / T=8) | `readout_t{1,8}_288x512_fp32.om` | 25 MiB |
| point head | `point_288x512.om` | 51 MiB |

### 端到端耗时（device only，不含 CPU 胶水）

| 阶段 | T=1 | T=8 |
| --- | ---: | ---: |
| encoder | 72.1 ms | 503.5 ms |
| frame block × 16 | 7.9 ms / 次 | 45.0 ms / 次 |
| global block × 16 | 7.0 ms / 次 | 103.0 ms / 次 |
| readout | 7.4 ms | 44.9 ms |
| point head × T | 64.2 ms / 帧 | 64.0 ms / 帧 |
| 组合前向合计 | **380 ms** | **3437 ms** |

与文档 v038 的 8 机位常驻组实测对得上：文档"编码器与几何解码器 2.826 s、点图头 0.467 s"，
本实现是 2.92 s 与 0.51 s（同一张 310P7 RC，CANN 版本不同）。fp32+allow 与 acfp16 两种
口径的耗时差 <1%（383 ms vs 380 ms）。

### 关于精度模式：为什么不是"全 fp16 图"

实测真权重下 encoder 残差流的 absmax 在 block 0 就达到 **1.30e5**，且 18 层几乎恒定
（真实照片与合成输入都一样）——超限来自模型里学出来的 `encoder.prefix_tokens` 本身，
不是输入内容。因此：

* **把整个模块 cast 成 fp16 必然溢出**（残差流被塞进 fp16），这条路不通；
* 上游用的是 **bf16 autocast**（残差 fp32、只把 MatMul/Conv 输入转低精度）。bf16 在本板
  ATC 上不可用：`atc --precision_mode=... ` + bf16 ONNX 直接 `RunAllSubgraphs failed`；
* 正确形态是 **fp32 ONNX 图 + `--precision_mode=allow_fp32_to_fp16`**：cube 走 fp16、
  累加与残差保持 fp32。本目录的 encoder / frame / global / readout 都用这一档，
  点图头沿用文档口径（也是 `allow_fp32_to_fp16`）。

这也是对 [兼容性记录](../docs/npu-ada/archive/Pi4_310P7_兼容性问题与适配记录.md)里
"仅点图头改用 allow_fp32_to_fp16、其余保持 must_keep_origin_dtype" 的修正：
在该文档的 fp16 图口径下这样分是可行的，但只要残差流进 fp16 就会溢出，
所以本实现统一走 fp32 图 + allow_fp32_to_fp16。

## 6. 状态与已知限制

已完成并验证：

* 环境与工具链（容器配方、torch 2.9.0+cpu、pyACL、ATC on CANN 9.0.T3）；
* 5 类图在 T=1 与 T=8 下的导出 + ATC 编译（产物见上表）；
* ACL 运行时（`runtime/acl_models.py`、`runtime/geometry_om.py`），逐帧点图头与位姿/尺度
  的 CPU 衔接；
* 几何主干端到端数值对拍：T=1 与 T=8 都是 `GEOMETRY_OM_PASS`，偏差 1e-3~1e-2。

未纳入本批（下一批候选）：

| 项 | 状态 | 阻塞点 |
| --- | --- | --- |
| 3 轮稀疏细化（`depth_refiner`）的 `Gather→Reshape→Gemm` 图 | 未实现 | 本机没有 CUDA + flex_gemm，**无法构造参考输出**；没有 goldens 就只能自证一致性，不能证明与原模型等价。有 GPU 环境或 v038 记录的逐店产物后才能定标 |
| 运动/跟踪分支（tracker、motion_decoder、motion_mask） | 未导出 | 不在几何路径上；权重也未搬运 |
| INT8（AMCT PTQ） | 未开始 | 板上已有 `swr…/amct:8.5.0-310p-ubuntu22.04-py3.11` 镜像；须先有 fp16/fp32 的量化前基线才能算偏差预算 |
| 大分辨率（如 1920×1088） | 未验证 | 文档记录该形状需 opset 17 降级 + `ReduceMean` 轴改写；本实现从一开始就用 opset 17，但未在该形状做过 ATC 与内存实测 |

权重体积：完整 checkpoint 1.86 GiB；几何路径子集（encoder/decoder/refiner/point head 转
fp16，camera/metric 保 fp32）757 MiB，可跨窄带链路搬运，
见 [tools/extract_subset.py](tools/extract_subset.py)。

## 7. 与 v038 记录的差异

| 项 | v038 记录 | 本实现 | 原因 |
| --- | --- | --- | --- |
| 编码器/解码器精度模式 | 图侧 fp16 + `must_keep_origin_dtype` | fp32 图 + `allow_fp32_to_fp16` | 真权重下残差流 absmax 1.30e5 > fp16 上限，纯 fp16 图必溢出；bf16 在本板 ATC 不可用 |
| 大形状导出 | 用 ONNX symbolic 占位避免主机侧真算 | 逐 Block 出图，天然不需要 symbolic | 单 Block 的 tracing 代价可忽略，且顺带把时间门变成图输入 |
| 解码器粒度 | 16 轮整图 | 单 Block + 16 次调用 | 同一份图复用 16 次，编译产物小 4 倍 |

## 8. 稀疏细化（进行中，已完成 conv）

[v038 记录](../docs/npu-ada/archive/Pi4_310P7_兼容性问题与适配记录.md) 把稀疏细化拆成
"CPU 构造索引 + NPU `Gather → Reshape → Gemm`"。这一步最难的不是算子，而是**语义**：
`flex_gemm` 是 CUDA/Triton 实现，本板没有 GPU，凭空实现只能自证一致。

做法：把上游钉死的那版 `flex_gemm`（commit `b2fadb2`）读通，并让它在本板**不靠 CUDA 跑起来**
——`config._USE_PYTORCH_FOR_TEST = True` 会把邻域查找切到纯 PyTorch，GEMM 本来就是
`index_select + addmm`；再给 `triton` 打一个只用于导入的桩（不启动任何 kernel）。
于是「真值」就是库本身，而不是我的复刻。

从源码钉死的语义（`flex_gemm/ops/spconv/functions.py` L95-105、`ops/utils.py` L73-82）：

| 项 | 取值 |
| --- | --- |
| 权重布局 | `(C_out, K1, K2, K3, C_in)`——核维度在 `C_in` **之前**，和 torch 卷积相反 |
| bias | 模块默认有；`addmm(bias, im2col, W.view(Co, V*Ci).T)` |
| 邻域枚举 | `itertools.product` 的 C-order（最后一个空间维变化最快） |
| 缺失邻居 | 邻域索引 `-1`，`clamp_min(0)` 后 `masked_fill` 置零 |
| 池化 mean | `sum / 每个输出格的非空计数`（不是除以核体积） |
| 上采样 nearest | 输出坐标取 `floor(coord / scale)` 的父格 |

校验结果（`--rebuild` 用同一份权重编 OM，再与 flex_gemm 对拍）：

```
[truth] shape=(1000, 32) absmax=2.333
[atc]   ok= True
[om   ] rel_max_err=4.191e-04 max_abs=9.776e-04 (ref max 2.33)
SPARSE_GEMM_MATCH
```

`4.2e-4` 就是 fp16 表的量化底线（fp16 epsilon 5e-4），说明 OM 侧只剩精度损失、没有语义错。

仍未完成：`SparsePool3d` / `SparseUpsample3d` 与 `SparseUNet` 的组装。
这两支在库里**没有纯 Python 回退**（会直接拉起 Triton kernel），所以只能按上表语义实现，
不能像 conv 那样用库本身对拍——这是本路径目前唯一的"自证"环节。

### 细化整链路（conv 上设备）

`sparse/compare_refiner.py`：同一份权重、同一段 geometry，只把卷积换成 OM：

```
[cpu conv] 28.6s points=(1, 64, 64, 3) finite=True
[om  conv] replaced 20 convolutions
[om  conv] 28.5s points=(1, 64, 64, 3) finite=True
[cmp] rel_max_err=3.161e-02 max_abs=4.177e-02 (ref max 1.321)
REFINER_OM_MATCH
```

`3.2e-2` 是 3 轮迭代在 fp16 GEMM 上的累积误差（单次卷积只有 `4.2e-4`），可接受。

**耗时上两者一样（28.5s vs 28.6s），原因不是 GEMM**：当前瓶颈是 Python 里 O(N·27) 的邻域索引构造，
64×64 输入下卷积本身在设备上很快。这也印证了 v038 记录里的结论——稀疏细化的成本在 CPU 侧；
他们的 `186.44s → 51.13s` 是更大的场景加更快的索引实现，这部分本实现还没做优化。

### 组件清单（稀疏）

| 文件 | 作用 |
| --- | --- |
| `sparse/flex_gemm_torch.py` | 三个算子的 **torch 原生等价实现**（device-agnostic；板上无 GPU/NPU 后端，故运行在 CPU。卷积语义与库逐位一致） |
| `sparse/probe_flexgemm_reference.py` | 让真 flex_gemm 在无 CUDA 板子上跑起来（triton 桩 + 纯 PyTorch 邻域路径） |
| `sparse/export_sparse_gemm.py` | 追踪导出 `Gather→Reshape→MatMul` |
| `sparse/build_sparse_om_handmade.py` | 手写 ONNX（C≥256 时 tracing 会物化 226 MB 中间量，慢几十倍） |
| `sparse/validate_sparse_gemm.py` | 单算子对拍（真 flex_gemm 作真值） |
| `sparse/om_conv.py` | 用 OM 替换 `SubmanifoldConv3d`，索引表 + 分块调用 |
| `sparse/compare_refiner.py` | 细化整链路 CPU vs OM 对比 |

## 9. 完整 OM 路径（几何 + 细化）

`runtime/pipeline.py`：`Pi4OM.run(images)` 一条链路走完
编码器 → 16×(帧内+全局) → 读出 → 逐帧点图头 → 3 轮细化的 20 个稀疏卷积，
全部重的算子在设备上；CPU 只做归一化、位置/时间门、位姿与度量的两个小头、
细化里的索引表与池化/上采样。

对照物是纯 torch/CPU 的同一条链（`validate/compare_full.py`，64×64，同权重同输入）：

```
[ref] 30.7s (torch CPU, all stages)
[om ] 20 convolutions on device
[om ] 29.5s
[cmp]
  local_points   rel_max_err=4.395e-02 max_abs=6.143e-02 (ref max 1.398)
  confidence     rel_max_err=1.391e-02 max_abs=1.036e-03 (ref max 0.074)
  camera_poses   rel_max_err=1.851e-02 max_abs=1.938e-02 (ref max 1.047)
  metric_scale   rel_max_err=1.655e-03 max_abs=5.861e-02 (ref max 35.404)
PIPELINE_OM_PASS
```

误差的层级是清楚的：单算子（卷积）4.2e-4 → 单阶段（encoder/decoder/点图头）1e-3~1e-2 →
三轮细化累积 4.4e-2。要再压只有一条路：细化 GEMM 改 fp32（当前 fp16 cube）。

耗时上 OM 与 CPU 相当（29.5s vs 30.7s），原因同上——瓶颈是 Python 的邻域索引，
不是设备算力。这一点在 v038 记录里也是同样结论，他们的加速来自更大的场景和更快的索引实现。

## 10. onnxslim 对照（补做）

`ascend-om-deployer` 的 Workflow 3 把 ONNX → OM 指派给子 skill
`ascend-onnx-atc-pipeline`，该 skill 的 Workflow 4 是硬规则：**任何 ONNX 进 ATC 前
必须先过 `auto_optimizer pipeline`，产出 `original / onnxslim / auto_optimizer` 三个候选**，
ATC 按 `auto_optimizer → onnxslim → original` 回退。

本移植**没有做这一步**——12 张图都是 legacy 导出后直接进 ATC。下面是把缺的补上后的实测。

环境：`onnxslim 0.1.94` 镜像自带；`onnx_optimizer`（提供 `auto_optimizer`）没有，未搬；
`onnx 1.14.0`（skill 基线是 1.16.1）；`ais_bench` 有。

图级结果（`tools/onnxslim_compare.py`）：

| 图 | 原始 | onnxslim | 节点差 | 体积差 | 耗时 |
| --- | --- | --- | ---: | ---: | ---: |
| `point_288x512` | 843 节点 / 87.5 MiB | 210 节点 / 153.4 MiB | **-633** | **+65.9 MiB** | 7.5 s |
| `encoder_t1_288x512_acfp16` | 2822 节点 / 438.6 MiB | 1546 节点 / 438.9 MiB | **-1276** | +0.2 MiB | 51.0 s |

观察：

* 节点数减半（主要吃 `Constant`：963 → 0 附近），符合 onnxslim 常量折叠的预期；
* **点图头的体积反而涨了 65.9 MiB**，initializer 126 → 147——常量折叠把子图算成了新常量，
  对本来就"权重为主"的图是净增，会直接拖慢 OM 加载与搬运；
* encoder 体积持平，但算子构成变了（`Reshape +128`、`Cast +126`、`MatMul +73`、`Add +109`、
  `Mul +75`），说明有复合算子被展开成原语——对 ATC 是否更友好要看编译与数值，不能只看节点数。

结论（图级已可确定）：**onnxslim 不是免费的**。它能显著减节点，但在本模型这种"权重占体积
绝对多数"的图上，收益不是体积而是图结构；是否值得进主流程，要看 ATC 编译时间与数值是否守住。

## 11. 基线（512×288 / 8 视角 / 常驻 / 全 OM）

> **注意有两个基线版本**：[v1](baseline/v1/README.md) 是冻结的原始实现（108.61 s）；
> [v2](baseline/v2/README.md) 是性能优化后（**78.24 s**，0.97× v038）。两者用同一批 OM，
> 差别只在运行时代码。下面这节保留 v1 的数字，便于对照"优化前是多少"。


> **本节的数字已冻结在 [baseline/v1/](baseline/v1/README.md)**：逐产物 `sha256`、环境版本、
> 复现与校验命令。改动任何产物请新建 `v2/`，不要覆盖 v1。


先用向量化索引把细化拉到可测区间（`flex_gemm_torch.py` 保留 Python 版做参照，
`tools/check_index_equivalence.py` 逐位校验：`INDEX_EQUIVALENCE_OK`，
conv `max_abs=0.0`、池化/上采样完全相同）。细化从 ~17 min/帧降到 **13.9 s/帧**（约 73×）。

`tools/baseline_store.py`，真权重、8 视角、8 机位形状、两次运行取中位数：

| 环节 | 本实现 | v038 记录 | 比值 |
| --- | ---: | ---: | ---: |
| 预处理 | 0.13 s | — | — |
| 编码器 | 0.54 s | 2.826 s（含解码器+读出） | — |
| 解码器 | 2.53 s | 同上 | — |
| 读出 | 0.04 s | 同上 | — |
| （几何小计） | **3.11 s** | **2.826 s** | **1.10×** |
| 逐帧点图头 | 0.51 s | 0.467 s | 1.09× |
| 三轮稀疏细化 | **101.40 s** | **65.472 s** | **1.55×** |
| CPU 位姿 + 度量 | 3.44 s | 11.322 s | **0.30×** |
| **前向合计** | **108.61 s** | **80.442 s** | **1.35×** |

输出统计（同一跑）：`local_points (1,288,512,3)`、深度 1.442–1.731、`confidence` 均值 0.1176、
`metric_scale` 1.199–1.441、8 个位姿旋转行列式全为 1（正交）、全部有限；
进程峰值 RSS 3.6 GiB。

结论：

* **几何与点图头已经和 v038 对齐**（差 9–10%）；
* 位姿/度量这一段本实现比文档快 3.3×（文档那 11.322 s 含 TorchNPU 侧的设备张量往返，这里是纯 CPU）；
* 差距集中在细化（1.55×）——本实现每次卷积都重建邻域索引，文档用 `neighbor_cache` 在同层 conv1/conv2
  与三轮之间复用；补上复用预计能再吃掉一半；
* 合计 1.35×，在"不同 CANN 版本 + 不同实现"的范围内，**可以当基线用**。

`PCK AUC` 这一列仍然无法产出：需要 30 家店 241 张冻结照片 + v038 评分器（内网），本机没有。

## 12. 真实分辨率全链路数值对拍（512×288 × 8 视角）

`validate/compare_full.py --views 8 --height 288 --width 512`，同权重同输入，
参考侧是纯 torch/CPU 的同一条链（371.3 s），OM 侧 107.7 s：

```
[cmp]
  local_points   rel_max_err=6.792e-02 max_abs=1.138e-01 (ref max 1.675)
  confidence     rel_max_err=1.524e-02 max_abs=3.719e-03 (ref max 0.244)
  camera_poses   rel_max_err=6.455e-03 max_abs=6.455e-03 (ref max 1.000)
  metric_scale   rel_max_err=2.081e-02 max_abs=3.061e-02 (ref max 1.471)
```

读数（**没有用统一门限，逐项看**）：

* `camera_poses` 6.5e-3、`confidence` 1.5e-2、`metric_scale` 2.1e-2 —— 都在 fp16 GEMM 的预期量级；
* `local_points` **6.8e-2**（max_abs 0.114 / 参考最大 1.675），比 64×64 的 4.4e-2 高一档。
  脚本按我之前随手设的 `5e-2` 打了 `PIPELINE_OM_MISMATCH`——**那个门限是我自己定的，
  不是文档或规范给的**，所以这一行应该读成"点图深度偏差 6.8%，需要业务口径判定"，
  而不是"不合格"。

误差随分辨率上升，最可能来源是细化里 `im2col` 沿 `27×C` 的 fp16 累加：512×288 的
第 0 层有 147,456 个体素，比 64×64 多 36 倍，同样的相对误差在 3 轮残差里累积得更明显。

两条可选收敛路径（都还没做）：

1. **细化 GEMM 改 fp32**（现在 `must_keep_origin_dtype` 的 fp16 图）。文档 §3 本来就写
   "输出回 CPU FP32 加 bias"，把 cube 也保 fp32 是最直接的收敛手段；代价需实测——
   细化里索引构造占大头，GEMM 提升 fp32 未必显著变慢。
2. 接受 6.8e-2，写进交付说明作为已知精度边界，等 PCK AUC 数据可测时再定。

另外一个副产品：**全 CPU 参考 371.3 s vs 全 OM 107.7 s（3.4×）**——这是这条 OM 路径的
实际收益，比 v038 那份"常驻 vs 新进程"的对比更能说明问题。

## 13. 稀疏 GEMM 的 msprof 采集与分析

RC 板采不了可分析的 profiling（`--export=on` 不支持、host 侧分析被跳过、AICore 恒 0%），
改在健康的 `310P-ema`（310P3×4）上用同一个 OM 采集。完整数据与结论见
[profiling/README.md](profiling/README.md)，分析报告是 [profiling/op_report.md](profiling/op_report.md)。

三条要点：

1. **同一批 OM 在健康机快 1.8×**（c512：37.02 ms → 20.88 ms，带宽 4.1 → 7.3 GB/s）——
   这是 RC 板共享内存缺陷的量化后果。
2. **设备侧瓶颈不是矩阵乘**：`GatherV2` 占 56.2% 且 scalar-bound，`BatchMatMulV2`
   占 43.8%（大 shape cube 利用率 94%，健康）。
3. **算子级 profiling 只看到约 1/3 的成本**：c512 一次调用墙钟 20.88 ms，
   `ModelExecute` 只报 6.5 ms，缺口 ~14 ms 是 151 MB 特征表上传，`op_summary` 与
   `api_statistic` 都没归到它——这正是"同 conv 多块不重复传表"能省 28% 的原因。

## 14. 精度归因：把细化 GEMM 改成 fp32 的零结果（反证）

### 14.1 结论先说

**稀疏 GEMM 的计算精度不是这条链路的误差来源。** 把细化里 5 个通道的 GEMM 全部改成 fp32 后，
四个下游输出与 fp16 版**逐位相同**（相对误差四位有效数字全等），耗时涨 12.8 倍。

所以：**不要再往"细化 GEMM 的 fp16 累加"上投入**。它既不是问题，改它也没有收益。

### 14.2 实验设置（可复现，单变量）

| 项 | 取值 |
| --- | --- |
| 假设 | 点图偏差来自细化 `im2col`(27×C) 的 fp16 累加，改 fp32 应收敛 |
| 唯一变量 | 稀疏 GEMM 的 dtype（fp16 ↔ fp32），其余全部固定 |
| 权重 | `pi4_geom.safetensors`（SHA-256 前缀 `fefacac1…`，与 v038 记录同源） |
| 输入 | `real_frame.png`（512×288），`--views 1`，seed 0 |
| 参考 | 纯 torch/CPU 同一条链（46.8 s / 48.6 s） |
| fp32 OM | `build_sparse_om_handmade.py --dtype fp32`：权重与 IO 全 FP32 + `--precision_mode=must_keep_origin_dtype` |
| 编译结果 | 32/64/128/256/512 五个通道**全部 ATC 通过**——310P 支持 fp32 MatMul，不是"编不出来" |

```bash
# fp16 基线
python3 npu_om/validate/compare_full.py --weights … --om-dir /work/om \
  --sparse-om-dir /work/om_sparse512 --views 1 --height 288 --width 512 \
  --tag fp32 --sparse-table-rows 147457 --sparse-dtype fp16 --image /work/omtest/real_frame.png
# 只把最后一项换成 --sparse-dtype fp32 重跑
```

### 14.3 结果（反证本身）

| 输出 | fp16 GEMM | fp32 GEMM | 差异 |
| --- | ---: | ---: | --- |
| `local_points` rel_max_err | 1.995e-01 | **1.995e-01** | 无 |
| `confidence` | 3.691e-02 | **3.691e-02** | 无 |
| `camera_poses` | 1.337e-02 | **1.337e-02** | 无 |
| `metric_scale` | 5.478e-02 | **5.478e-02** | 无 |
| `local_points` max_abs | 5.609e-01 | **5.609e-01** | 无 |
| OM 侧耗时 | 15.0 s | **191.5 s** | **12.8×** |

原始日志：[cmp_1view_fp16.log](reports/cmp_1view_fp16.log) · [cmp_1view_fp32.log](reports/cmp_1view_fp32.log)

### 14.4 为什么这个反证成立

* fp16 的相对精度是 5e-4；细化里一次 `im2col @ W` 是 27×C（C 最大 512）项的归约，
  若累加精度参与结果，fp16→fp32 **必然**在第四、五位有效数字上改变数值；
* 实测四个输出连同 `max_abs` **一位不差**；
* 只有一个解释：**GEMM 精度对最终偏差的贡献低于本次对比的观测分辨率**（相对量级 <1e-6），
  即误差 100% 来自 GEMM 之外的环节。

这是"排除法"证据，不是"找到了原因"的证据——两者在 14.5 里分开写。

### 14.5 误差在哪：一个待证伪的推断

已知事实：单阶段与参考差 1e-3~1e-2（§5），端到端却是 6.8e-2（8 视角）到 2.0e-1（单视角）。
中间必然有放大环节。最符合现有证据的机制是**离散量化**：

1. 几何路径在设备上是 fp32 图 + `allow_fp32_to_fp16`，cube 仍走 fp16，与纯 fp32 参考差 1e-3~1e-2；
2. 细化每轮重算 `bins = round(log_depth * 256)`，**1e-3 的深度差就足以跨越 bin 边界**；
3. bin 一变，体素坐标变，稀疏邻域结构随之改变——这是**不连续**变换，误差不会被平均掉，
   而是被结构替换放大；下一轮继续。

**这一步是推断，不是证明。** 我没有做的验证：

* 没有统计每轮 `round` 后的坐标翻转比例；
* 没有做"固定坐标、只换特征精度"的隔离实验；
* 没有把 bin 计算提到 CPU fp64 再重跑来对比。

要证实（或证伪）它，最小实验是：把 `bins` 的计算强制在 CPU fp64 上做、其余不变，看端到端误差
是否显著下降。**本轮未做。**

### 14.6 对交付口径的影响

| 场景 | `local_points` | 其他输出 |
| --- | ---: | --- |
| 8 视角 512×288（真实工作负载） | 6.8e-2 | 位姿 6.5e-3、置信度 1.5e-2、尺度 2.1e-2 |
| 1 视角 512×288 | 2.0e-1 | 位姿 1.3e-2、置信度 3.7e-2、尺度 5.5e-2 |
| 1 视角 64×64 | 4.4e-2 | — |

偏差随视角减少而放大，与"多视角约束几何"一致；真实负载（4~13 机位）落在 6.8e-2 这一档。

顺带记录一条**已撤回的建议**：本 README 早期版本把"细化 GEMM 改 fp32"列为收敛手段，
14.3 的反证已否定它，不要再重走。

唯一还没被排除的变量是**几何路径本身的精度**（`force_fp32` 或对 MatMul 用 `keep_dtype`）。
成本高、收益未知，本轮明确不做。

### 14.7 附注：fp32 那 12.8× 不是设备慢

跑 fp32 时 `npu-smi` 的 AICore 一直是 0%，进程 CPU 315% —— 时间花在主机侧：
`OMConv` 每次调用都重建整张表，512 通道时表是 `147457×512×4 B = 302 MB`，fp32 让这份开销翻倍。
若要真正评估 fp32 GEMM 的设备成本，必须先修"按层复用一张表"，否则这个 12.8× 只反映我的运行时实现。
