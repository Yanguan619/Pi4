# Ascend 算子级 Profiling 分析报告

- 数据来源：`.upload\prof\prof_sp\PROF_000001_20261203092435136_00005416LRLKHKJC\mindstudio_profiler_output`
- 算子实例：130（2 个/迭代），算子类型 2 种，迭代数 65
- 单迭代时延：mean=2503.4 us σ=2074.3 us min=734.0 max=6473.7（波动 82.86%）
- Host InputCopy: avg=2.78 us × 65 次
- Host ModelExecute: avg=2526.93 us × 65 次
- Host OutputCopy: avg=0.23 us × 65 次
- 设备侧算子总耗时：**2.416 ms/迭代**

> 口径：`mac`=Cube 矩阵乘、`vec`=Vector、`scalar`=标量（计算）；`mte1`=GM→UB 搬入、`mte2`=UB→GM 搬出、`mte3`=旁路搬运（搬运）。分项间存在流水重叠，总时长 ≥ max(分项)。带宽为按 shape/dtype 的估算值。

## 1. 模块级分解（每迭代，ms）

| 模块 | 算子数/it | ms/it | mac | vec | scalar | mte1 | mte2 | mte3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 自定义算子 | 1 | 1.358 | 0.000 | 0.000 | 0.977 | 0.000 | 1.588 | 0.184 |
| other | 1 | 1.058 | 0.411 | 0.102 | 0.075 | 0.145 | 0.797 | 0.119 |

## 2. 算子类型汇总（每迭代）

| 算子类型 | 个/it | ms/it | 占比 |
|---|---:|---:|---:|
| GatherV2 | 1 | 1.358 | 56.2% |
| BatchMatMulV2 | 1 | 1.058 | 43.8% |

## 3. Top-15 算子 × shape 明细（计算 vs 搬运，us/次）

| 算子 | InputShape | us/次 | 个/it | mac | vec | scalar | mte1 | mte2 | mte3 | cube% | 估算MB/次 | 估算GB/s | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BatchMatMulV2 | 8192,13824;32,864,16,16 | 3425 | 0 | 1541 | 336 | 254 | 515 | 2513 | 353 | 94 | 249.0 | 72.7 | cube-bound(计算瓶颈·健康) |
| GatherV2 | 147457,512;221184; | 2905 | 0 | 0 | 0 | 2191 | 0 | 3544 | 579 | 0 | 378.4 | 130.3 | scalar-bound(标量瓶颈) |
| GatherV2 | 147457,256;221184; | 1535 | 0 | 0 | 0 | 1025 | 0 | 1822 | 180 | 0 | 189.6 | 123.5 | scalar-bound(标量瓶颈) |
| BatchMatMulV2 | 8192,6912;16,432,16,16 | 1111 | 0 | 385 | 88 | 65 | 129 | 817 | 120 | 94 | 121.0 | 108.9 | mem-bound(搬运瓶颈) |
| GatherV2 | 147457,128;221184; | 1084 | 0 | 0 | 0 | 652 | 0 | 1261 | 88 | 0 | 95.3 | 87.8 | scalar-bound(标量瓶颈) |
| GatherV2 | 147457,64;221184; | 712 | 0 | 0 | 0 | 527 | 0 | 778 | 47 | 0 | 48.1 | 67.5 | scalar-bound(标量瓶颈) |
| GatherV2 | 147457,32;221184; | 553 | 0 | 0 | 0 | 492 | 0 | 538 | 24 | 0 | 24.5 | 44.2 | scalar-bound(标量瓶颈) |
| BatchMatMulV2 | 8192,3456;8,216,16,16 | 414 | 0 | 99 | 50 | 34 | 64 | 368 | 58 | 91 | 59.6 | 144.1 | mem-bound(搬运瓶颈) |
| BatchMatMulV2 | 8192,1728;4,108,16,16 | 223 | 0 | 25 | 22 | 13 | 14 | 201 | 41 | 92 | 29.6 | 132.6 | mem-bound(搬运瓶颈) |
| BatchMatMulV2 | 8192,864;2,54,16,16 | 116 | 0 | 6 | 13 | 9 | 4 | 87 | 25 | 92 | 14.7 | 127.6 | mem-bound(搬运瓶颈), vec-path-matmul(矩阵乘走向量路径) |

## 4. 内存峰值（fusion_op，Top 10，KB）

| 融合算子 | in | out | weight | workspace | total |
|---|---:|---:|---:|---:|---:|
| PartitionedCall_gather_gatherv2_3 | 148321 | 221184 | 0 | 0 | 369505 |
| PartitionedCall_gather_gatherv2_3 | 74593 | 110592 | 0 | 0 | 185185 |
| PartitionedCall_gather_gatherv2_3 | 37728 | 55296 | 0 | 0 | 93024 |
| PartitionedCall_gather_gatherv2_3 | 19296 | 27648 | 0 | 0 | 46944 |
| PartitionedCall_gather_gatherv2_3 | 10080 | 13824 | 0 | 0 | 23904 |

融合算子 IO+权重合计：**701.7 MB**

## 5. 瓶颈结论与优化建议

- **cube-bound(计算瓶颈·健康)**：BatchMatMulV2（8192,13824;32,864,16,16…）合计 0.69 ms/迭代 — 处理建议见 references/bottleneck_rulebook.md
- **scalar-bound(标量瓶颈)**：GatherV2（147457,512;221184;…）合计 0.58 ms/迭代 — 处理建议见 references/bottleneck_rulebook.md
- **mem-bound(搬运瓶颈)**：BatchMatMulV2（8192,6912;16,432,16,16…）合计 0.22 ms/迭代 — 处理建议见 references/bottleneck_rulebook.md
- **vec-path-matmul(矩阵乘走向量路径)**：BatchMatMulV2（8192,864;2,54,16,16…）合计 0.02 ms/迭代 — 处理建议见 references/bottleneck_rulebook.md

---
*带宽/字节数为按 Input/Output Shapes + Formats + DataTypes 的估算值；模块归因可用 `--map` / `--map-file` 定制。*
