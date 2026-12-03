# GPU → 昇腾 NPU 适配审查报告

> 内部审查产物（按 `gpu-to-npu-adapt-agent` 约定不进入 ModelZoo 等交付仓）。

## 1. 执行摘要

| 项目 | 内容 |
| --- | --- |
| 原始代码仓库 | `E:\Projects\Pi4`（π⁴，上游 `32dfbea9ce…`；本仓另有适配记录提交） |
| 审查日期 | 2026-12-03 |
| 目标形态 | **ONNX → ATC → OM**（阶段 0b 的第三种形态） |
| 适配状态 | **⚠️ 部分适配**：几何主干 + 稀疏细化已在 OM 上跑通并对拍；tracking 分支、1920×1088、INT8 未做；**GPU golden 与任务指标（PCK AUC）未验证** |
| 识别堵点 | 8 条 |
| 已适配 | 5 条（含 2 条"绕开而非移植"） |
| 未闭环 | 2 条（tracking 分支、大分辨率）+ 1 条未验证项（任务指标） |
| 关键数字 | 512×288 / 8 视角 / 常驻 **78.24 s**；逐阶段对 CPU 参考 1e-3~1e-2；稀疏卷积对真 flex_gemm 4.2e-4 |

## 2. 环境固化（阶段 0·前置）

| 项 | 值 |
| --- | --- |
| 主机 / alias | `310PRC-24G-微店`（192.168.137.62，Ascend 310P7 RC，无外网） |
| 镜像 repo:tag | `om-310p:cann9.1.0` |
| 镜像 digest | `sha256:620a5b86bd2f130da4291514bf97605809f6f09d980c3cee0d98936b62d0b889` |
| 容器名 / 挂载 | `pi4om`，`/data/pi4om → /work`；设备与挂载照抄该板已在跑的工作容器 |
| python / torch / torch_npu | 3.11.10 / 2.9.0+cpu / 2.9.0.post2.dev20260401（OM 路径不依赖后者） |
| CANN / 驱动 | CANN 9.0.T3（`cann-9.0.T3`）/ 驱动包 `24.1.t35` |
| NPU 型号 × 卡数 | 310P7 ×1（`npu-smi` 报 310P7，ATC 用 `Ascend310P1`） |
| numpy 等关键版本 | numpy 1.26.4 / onnx 1.14.0 / onnxruntime 1.16.0 / pillow 11.2.1 / safetensors 0.7.0 |
| 依赖锁 / 复原脚本 | [requirements-npu.txt](requirements-npu.txt)（310P 实测版本）；容器启动参数见 unum_ops issue #9（原 `npu/env_setup.sh` 已删除） |

环境方面踩到并已固化进脚本的三个坑：`PYTHONPATH` 只能追加（覆盖会让 ATC 报 `EC0010 No module named 'tbe'`）；
容器缺 `/dev/user_config`、`/var/slogd`、`/var/dmp_daemon` 时 `acl.init()` 会**静默挂死**；
镜像里 torch 默认 autoload `torch_npu`，设备节点不全时 `import torch` 直接卡住。

> **补充采集环境**：RC 板的 msprof 无法导出可分析数据（`--export=on` 不支持、host 侧分析被跳过），
> 因此 profiling 在另一台健康机 `310P-ema`（310P3×4）的 `ascend-inference:latest` 容器里完成，
> 同一批 OM 直接可跑。详见 [npu_om/profiling/README.md](npu_om/profiling/README.md)。

## 3. 阶段 0a 底座（native torch_npu eager）——**未通过，且未走这条路**

本板 `torch_npu` 的导入/设备初始化会挂死（早期探测：进程停在 `hrtimer_nanosleep`，无报错），
所以本移植**没有**建立 eager 底座，而是按 skill 允许的口径直接用 CPU torch 作 golden：

> "OM 的执行路径可以绕开它（能在 torch 上 trace/导出 ONNX 即可，CPU 也行），但数值对拍仍需要 golden"

代价必须写明：**CPU torch 只能给"实现一致性"的 golden，给不了任务指标 golden**。见 §7 未验证项。

## 4. 代码结构与入口

详见 unum_ops issue #9（需求正文，原 `npu/npu_design.md` 已迁出仓库）。要点：

- 上游 **推理入口两个**：`example.py`（CLI）、`huggingface/app.py`（Gradio），都硬编码 `.cuda()`；
- **无训练入口**、**无评测入口**（只发布权重与 demo）——所以任务级指标在仓库内无脚本可跑；
- GPU 依赖全部在 Python 层（`.cuda()`、`torch.autocast("cuda")`、`flex_gemm` 的 CUDA/Triton 内核），
  无 CUDA/C++ 源文件，无 `nvcc` 环节。

## 5. 迁移堵点

| # | 位置 | 问题 | 处理 | 状态 |
| --- | --- | --- | --- | --- |
| 1 | `pi4/models/pi4.py:57-60` | `images.device.type != "cuda"` 直接 raise | 不改源码；`Pi4OM` 走 OM，CPU 参考按子模块调用 | ✅ 已适配 |
| 2 | `example.py:57,60` | `.cuda()` 硬编码 | 未改原入口；新增等价入口 `npu_om/runtime/pipeline.py` + `tools/baseline_store.py` | ✅ 已适配（新增入口） |
| 3 | `pi4/models/pi4.py:86,122` | `torch.autocast("cuda", bfloat16)` | bf16 在本板 ATC 上不可用（`RunAllSubgraphs failed`）；改为图侧 fp16 autocast（GEMM 转 fp16、残差留 fp32） | ✅ 已适配 |
| 4 | `pi4/models/layers.py:83` | `F.scaled_dot_product_attention` 在 310P 报 `ERR01007` | `common/sdpa_patch.py`：Q 每 256 分块、FP32 softmax、概率回 fp16 乘 V | ✅ 已适配 |
| 5 | `pi4/models/refiner.py:4` | `flex_gemm` 稀疏卷积（CUDA/Triton），**无 NPU 后端** | 自实现 CPU 算子（与真库逐位一致）+ 把 GEMM 编成 OM（`Gather→Reshape→MatMul`，8192 行/块） | ✅ 已适配 |
| 6 | `pi4/models/heads/camera.py:43` | `torch.svd` 旋转正交化 | 保留在 CPU（与适配记录一致） | ✅ 已适配 |
| 7 | `pi4/models/heads/tracking.py`、`pi4.py:121-140` | tracking/motion 分支（tracker、motion_decoder、motion_mask） | 未导出 | ❌ 未适配（不在几何路径，权重也未搬运） |
| 8 | 1920×1088 输入 | 适配记录里记了三个 ATC 坑（`ConcatD` dtype、`MatMulV2` 首维、`ReduceMean axes`） | 未验证 | ⚠️ 未验证 |

## 6. 适配代码清单

| 文件 | 职责 | 变更类型 | 验证状态 |
| --- | --- | --- | --- |
| [npu_om/runtime/pipeline.py](npu_om/runtime/pipeline.py) | 全链路执行入口（几何 → 点图头 → 细化） | 新增 | ✅ 已跑通并对拍 |
| [npu_om/runtime/geometry_om.py](npu_om/runtime/geometry_om.py) | 几何主干执行器 | 新增 | ✅ |
| [npu_om/runtime/acl_models.py](npu_om/runtime/acl_models.py) | ACL session（加载/执行/释放/context 隔离） | 新增 | ✅ |
| [npu_om/sparse/flex_gemm_torch.py](npu_om/sparse/flex_gemm_torch.py) | 三个稀疏算子的 **torch 原生等价实现**（替代 flex_gemm；device-agnostic，本机无 GPU/NPU 后端故跑在 CPU） | 新增 | ✅ 与真库逐位一致 |
| [npu_om/sparse/om_conv.py](npu_om/sparse/om_conv.py) | 用 OM 执行稀疏卷积 | 新增 | ✅ rel 4.2e-4 |
| [npu_om/common/fp16_autocast.py](npu_om/common/fp16_autocast.py) | 图侧 autocast（替代 `torch.autocast("cuda")`） | 新增 | ✅ |
| [npu_om/common/sdpa_patch.py](npu_om/common/sdpa_patch.py) | SDPA 分块展开 | 新增 | ✅ |
| [npu_om/common/model_setup.py](npu_om/common/model_setup.py) | 权重加载 + flex_gemm 桩 | 新增 | ✅ |
| [npu_om/export/](npu_om/export/)、[npu_om/atc/](npu_om/atc/) | ONNX 导出与 ATC 编译 | 新增 | ✅ 10 张图零自定义算子 |
| [npu_om/tools/baseline_store.py](npu_om/tools/baseline_store.py) | 推理 + 基线采集入口 | 新增 | ✅ |
| [npu_om/validate/](npu_om/validate/) | 逐阶段 / 全链路数值对拍 | 新增 | ✅ |
| [requirements-npu.txt](requirements-npu.txt) | 环境复原（容器启动参数见 issue #9） | 新增 | ✅ 依赖已在 310P 实机核对 |

三件套的对应关系：本项目**没有改动上游入口**，因此没有 `npu_patch.py`；
`demo.py` / `eval.py` 的职责分别由 `tools/baseline_store.py`（推理 + 计时）与
`validate/compare_full.py`（对拍，非任务指标）承担——**没有 pretending 有评测集**。

## 7. 验证结果

### 7.1 环境 ✅

容器内 py3.11 / torch 2.9.0+cpu / CANN 9.0.T3 / ATC 可用；`acl.init` + `set_device` + OM 执行通过；
12 个产物的 sha256 已冻结（[baseline/v1/manifest.json](npu_om/baseline/v1/manifest.json)），
`freeze_baseline.py --against` 复验 `BASELINE_MATCH`（12/12）。

### 7.2 功能 ✅

- 全链路（encoder → 16×frame/global → readout → 逐帧点图头 → 3 轮细化）在 64×64 与 512×288 均跑通；
- 输出有限、位姿旋转行列式全为 1（正交）、深度落在合理区间；
- 10 张 OM 全部 ATC 编译通过，**零自定义 AscendC/TBE kernel**。

### 7.3 精度 ⚠️（相对 CPU 参考，非 GPU golden）

| 对象 | 结果 |
| --- | --- |
| 逐阶段（T=1，acfp16） | encoder 4.3e-3、decoder 7.9e-3、位姿 6.4e-4、点图 3.8e-4~1.3e-2 |
| 稀疏卷积（对**真 flex_gemm**） | 4.19e-4 |
| 全链路 512×288 × 8 视角 | 位姿 6.5e-3、置信度 1.5e-2、尺度 2.1e-2、点图 **6.8e-2** |
| 全链路 512×288 × 1 视角 | 点图 2.0e-1（偏差随视角减少而放大） |

### 7.4 性能 ✅（口径：端到端，含主机侧索引）

| 项 | 值 |
| --- | --- |
| 512×288 × 8 视角，常驻单进程 | **78.24 s**（v1 冻结时 108.61 s） |
| 对照 v038 适配记录 | 80.442 s → **0.97×** |
| 同输入纯 CPU 参考 | 371.3 s → OM **3.4×** |
| 设备侧单次稀疏 GEMM（健康 310P3） | 1.7–20.9 ms（比 RC 板快约 1.8×） |

### 7.5 未验证项（必须如实标注）

| 项 | 原因 |
| --- | --- |
| **GPU golden 精度/性能** | 手头无 GPU 机器，无法建立上游 CUDA 基线；所有精度数字都是相对 CPU torch |
| **任务指标（PCK AUC）** | 上游仓无评测入口；v038 评分器与 30 家店 241 张冻结照片都在内网 |
| torch_npu eager 底座（阶段 0a） | 本板 `torch_npu` 设备初始化挂死，未建立 |
| tracking / motion 分支 | 未导出，权重未搬运 |
| 1920×1088 分辨率 | 未跑过导出与 ATC，适配记录里的三个编译坑未复现 |
| INT8（AMCT） | 未开始 |
| 跨机型一致性 | 只在 310P7 RC 与 310P3 上各测过一段，未做同输入同产物对比 |
| **torch 原生实现的 GPU/NPU 可移植性** | `sparse/flex_gemm_torch.py` 是 device-agnostic 的 torch 原生实现（`index_select`/`matmul`/`searchsorted`/`unique`/`scatter`），但板上没有可用的 torch GPU/NPU 后端，**只验证了 CPU 上运行**；在 npu/cuda 上未跑过 |

## 8. 后续与限制

**短期（有量化依据）**

1. 特征表常驻设备：profiling 显示 c512 单次 20.9 ms 里约 14 ms 是 151 MB 表上传，
   按层缓存可把单次压到 6.5 ms 量级；
2. `Gather` 标量寻址（占设备时间 56%）与上一条同源，表更小更连续即可一起降。

**中期**

3. tracking 分支导出（需要 motion_decoder / tracker / motion_mask 的权重与 CPU 胶水）；
4. 1920×1088：先按适配记录复现那三个 ATC 坑的修法，再谈内存（记录里 10.92 GiB 工作区）；
5. INT8：板上已有 AMCT 镜像，但需要先有量化前基线（现在有 v2 了）。

**已知限制**

- 池化/上采样只有"源码语义 + 双实现一致"，无库级对拍（上游该路径无纯 Python 回退）；
- 点图 6.8e-2 是相对 CPU 参考的偏差，**没有业务口径判定**；
- 该偏差**不是稀疏 GEMM 精度造成的**（fp16/fp32 逐位相同，见 [npu_om/README.md §14](npu_om/README.md)）。

---
**报告生成时间**: 2026-12-03 17:35
**适配工程师**: AI Agent（NPU Adapter Reviewer）
**报告版本**: v1.0
