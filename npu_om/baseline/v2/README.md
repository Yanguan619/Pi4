# 基线 v2（性能优化后）

冻结日期：**2026-12-03**
相对 v1 的唯一差别：**运行时代码变快**，OM 产物一个字节都没动。

按 [v1 的冻结规则](../v1/README.md)，测量条件（实现版本）变了就必须新建版本，
所以 v1 原样保留、v2 复述新数字——两者用同一批 OM，这正好让"性能变化"和"产物变化"彻底分开。

## 结果

| 项 | v1 | v2 | 变化 |
| --- | ---: | ---: | ---: |
| 三轮稀疏细化（8 帧） | 101.40 s | **70.72 s** | −30.2% |
| **前向合计** | 108.61 s | **78.24 s** | **−28.0%** |
| 相对 v038 记录（80.442 s） | 1.35× | **0.97×** | 已快于记录 |

其余阶段不变（同一批 OM）：encoder 0.54 s、decoder 2.55 s、读出 0.05 s、点图头 0.51 s、
CPU 位姿 + 度量 2.69 s。两次运行 78.79 s / 77.69 s。

## 改了什么

对照性能优化 skill 的"内存访问 / 头尾开销"两类（我们无自定义 kernel，DoubleBuffer、
Tiling、bank 冲突等 kernel 级手段不适用）：

1. **邻域索引按坐标复用**。`pi4` 在同一个 `SparseResidual` 里用**同一份 coords** 调 conv1 和
   conv2；原先各建一次索引，现在命中缓存，每帧索引构造次数 60 → 30。
2. **同一 conv 的多块输出不再重复传表**。输出按 8192 行分块，而特征表在整次 conv 内不变；
   原先每个块都上传一遍整表（512 通道时 144 MiB/次），现在只传第一次。

`OMSession.run()` 因此多了个 `skip_upload=(0,)` 参数：跳过已就位的输入，只重传变化的那个。

## 正确性门（这次抓到一个真 bug）

规则：**优化不得改变任何输出**。判据是 v1 的 `depth_range` 与 `confidence_mean` 必须逐位重现。

| 版本 | depth range | confidence mean |
| --- | --- | --- |
| v1（冻结） | 1.442–1.731 | 0.1176 |
| 优化第一版 | 1.444–1.735 ❌ | 0.1176 |
| 优化修正版 | **1.442–1.731** ✅ | 0.1176 |

第一版缓存用 `coords.data_ptr()` 当键——分配器会把已释放张量的地址重新分配出去，
于是"命中"到了别的坐标的索引，深度图悄悄偏了 0.14%。修正方式是在缓存值里**持有 coords 张量**，
把身份固定住，地址就无法被复用。这个 bug 只看耗时完全看不出来（第一版还更快：71.94 s）。

## 产物未变

```
python3 npu_om/tools/freeze_baseline.py --against /work/repo/npu_om/baseline/v1/manifest.json
→ BASELINE_MATCH   (12/12)
```

v2 不另存 `manifest.json`：它冻结的产物集合与 v1 完全相同，直接引用 v1 那份，
避免同一个哈希写两遍漂移。日志见 [reports/baseline_v2_verify.log](../../reports/baseline_v2_verify.log)。

## 复现

```bash
python3 npu_om/tools/baseline_store.py --weights /work/weights/pi4_geom.safetensors \
  --om-dir /work/om --sparse-om-dir /work/om_sparse512 \
  --views 8 --height 288 --width 512 --tag fp32 --sparse-table-rows 147457 \
  --image /work/omtest/real_frame.png --repeats 2 --out /work/om/baseline_8v_opt2.json
# 预期 total ≈ 78 s
```

## 边界

* 精度结论与 v1 相同（改动未触及数值路径），见 [v1 的精度段落](../v1/README.md) 与
  主 [README §12/§14](../../README.md)。
* 仍未做：跨机器 profiling（本轮尝试的健康 310P 机器连接超时）、真 fp32 几何路径、
  运动/跟踪分支、1920×1088、INT8。
