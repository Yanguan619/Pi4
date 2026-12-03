# 基线冻结 v1

冻结日期：**2026-12-03**（Asia/Shanghai）
冻结对象：π⁴ 在 310P7 RC 上跑通的 OM 路径，及其 **512×288 / 8 视角 / 常驻单进程** 的基线数据。

这份目录回答一个问题：**"那个 108.61 s、点图 6.8e-2 的结果，到底是哪些字节跑出来的？"**
答案是下面这些哈希。任何重新编译都会改变它们——这正是冻结的意义：本基线指认的是**具体字节**，
不是"当时板子上恰好有的东西"。

## 冻结清单

| 文件 | 内容 |
| --- | --- |
| [manifest.json](manifest.json) | 12 个产物的 `sha256` / 字节数 / 路径 + 环境版本 |
| [measurements.json](measurements.json) | 冻结时刻的全部测量值（下节表格的原始出处） |
| [../../reports/](../../reports/) | 每条测量对应的原始日志 |

12 个产物（`manifest.json` 里逐个带哈希）：

| 类别 | 产物 |
| --- | --- |
| 几何（T=8，`fp32` 图 + `allow_fp32_to_fp16`） | `encoder_t8_288x512_fp32.om` / `frame_…` / `global_…` / `readout_…` |
| 点图头 | `point_288x512.om` |
| 稀疏 GEMM（`fp16` 图 + `must_keep_origin_dtype`，表 147,457 行、每块 8,192 行） | `sparse_gemm_c{32,64,128,256,512}.om` |
| 权重 | `pi4_geom.safetensors`（sha256 前缀 `7d3a8848…`；上游 `model.safetensors` 为 `fefacac1…`） |
| 输入 | `real_frame.png`（512×288，取自 `docs/assets/figure_skating.gif` 首帧） |

## 基线数字（冻结值）

| 环节 | 中位数 |
| --- | ---: |
| 预处理 | 0.128 s |
| 编码器 | 0.543 s |
| 解码器 | 2.534 s |
| 读出 | 0.044 s |
| 逐帧点图头（8 帧） | 0.515 s |
| 三轮稀疏细化（8 帧） | 101.403 s |
| CPU 位姿 + 度量 | 3.441 s |
| **前向合计** | **108.61 s** |
| 全 CPU 参考（同输入） | 371.3 s |
| v038 记录（8 机位常驻） | 80.442 s |
| 相对 v038 | 1.35× |

两次运行分别 109.82 s / 107.39 s；进程峰值 RSS 3,595 MiB；输出深度 1.442–1.731、
`confidence` 均值 0.1176、8 个位姿旋转行列式全为 1、全部有限。

### 精度（同权重、同输入、纯 CPU 参考）

| 项 | 值 |
| --- | --- |
| 端到端 8 视角：`camera_poses` / `confidence` / `metric_scale` / `local_points` | 6.46e-3 / 1.52e-2 / 2.08e-2 / **6.79e-2** |
| 端到端 1 视角：`local_points` | 2.00e-1（偏差随视角减少而放大） |
| 逐阶段（acfp16，T=1） | encoder 4.31e-3、decoder 7.90e-3、位姿 6.35e-4、点图 3.82e-4~1.30e-2 |
| 稀疏卷积（对**真 flex_gemm**） | 4.19e-4 |
| 向量化索引 vs Python 参照 | `INDEX_EQUIVALENCE_OK`（conv `max_abs=0.0`） |

## 环境（`manifest.json` 的 `environment` 字段）

Ascend 310P7 RC（`Ascend310P1` 编译）/ CANN 9.0.T3 / Python 3.11.10 / torch 2.9.0+cpu /
onnx 1.14.0 / onnxslim 0.1.94，镜像 `om-310p:cann9.1.0`。容器设备与挂载见主
[README §2](../../README.md)。

## 复现

```bash
# 板内（/work = /data/pi4om）
python3 npu_om/tools/baseline_store.py --weights /work/weights/pi4_geom.safetensors \
  --om-dir /work/om --sparse-om-dir /work/om_sparse512 \
  --views 8 --height 288 --width 512 --tag fp32 --sparse-table-rows 147457 \
  --image /work/omtest/real_frame.png --repeats 2 --out /work/om/baseline_8v.json
# 预期 total ≈ 108.6 s（单次 105–112 s 属正常波动）
```

## 校验（推荐每次改动后跑）

```bash
python3 npu_om/tools/freeze_baseline.py --against /work/repo/npu_om/baseline/v1/manifest.json
# 12/12 一致时输出 BASELINE_MATCH；任一产物变了输出 BASELINE_DRIFT (n)
```

冻结时刻的实测结果：

```
[verify] against …/v1/manifest.json (frozen as v1)
  ok  encoder_t8_288x512_fp32.om … ok  real_frame.png
BASELINE_MATCH
```

## 冻结规则

1. **不得覆盖 v1**。任何产物重编（哪怕只改了编译脚本）、权重重转、输入图更换，
   都改变 `sha256` → 必须新建 `v2/`，并在其中写明与 v1 的差异。
2. 测量条件也必须冻结：分辨率、视角数、进程模式、`sparse-table-rows`、`--tag`、`--sparse-dtype`。
   换任一项都是新基线。
3. 单次运行不算数。v1 的 `total` 是 2 次中位数；跨机器比较至少要 3 次。

## 已知边界（不在本基线断言范围内）

* **点图 6.79e-2** 是相对参考的偏差，没有业务口径判定——缺 `PCK AUC`（需 30 家店 241 张冻结
  照片 + v038 评分器，均在内网）。基线只冻结"这个数是多少"，不冻结"这个数够不够"。
* 这个偏差**不是稀疏 GEMM 精度造成的**：fp16/fp32 两版输出逐位相同，见主
  [README §14](../../README.md)。
* 未覆盖：运动/跟踪分支、1920×1088、几何路径真 fp32、INT8。
* 池化/上采样只有"源码语义 + 双实现一致"，没有库级对拍（上游无纯 Python 回退）。
