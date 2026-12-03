# 稀疏 GEMM 的 msprof 采集与分析

## 为什么换机器

本项目的目标板（310P7 RC，host/device 共享内存）**采不了可分析的 profiling**：

- `msprof --export=on` 在这版 CANN 9.0.T3 里是 `unrecognized option`，CSV 不导出；
- 采集结束报 `[WARNING] Not in host side, analysis is not supported`；
- 同一块板还表现为 `npu-smi` 拒绝 `proc-mem`、AICore 恒 0%。

按用户提示改用健康机 `310P-ema`：310P3 ×4、64 核、254 GB 内存，
容器镜像 `ascend-inference:latest`（Python 3.11 + torch 2.7.1 + CANN + atc + msprof）。
`Ascend310P1` 编出的 OM 在 310P3 上可直接跑（两者共用），因此没有重编，只是**重新用同一份
`build_sparse_om_handmade.py` 生成**（脚本现算权重的形状，零大文件传输）。

## 采集内容

对象是细化的 5 个稀疏 GEMM OM（32/64/128/256/512 通道，表 147,457 行、每块 8,192 行），
用 `tools/bench_sparse_gemm.py`（每通道 3 次预热 + 10 次计时）驱动，共 **65 次调用**：

```bash
msprof --output=/work/prof_sp --ai-core=on \
  python3 npu_om/tools/bench_sparse_gemm.py --om-dir /work/om_sparse --table-rows 147457 --runs 10
```

产物：`mindstudio_profiler_output/` 下 `op_summary` / `op_statistic` / `api_statistic` /
`task_time` / `step_trace`，完整目录 1.4 MB（本目录只留 3 张 CSV + 分析报告）。

## 跨机对照：同一批 OM，健康机快 1.8 倍

| 通道 | RC 板（共享内存） | 健康 310P3 | 有效带宽（RC → 健康） |
| ---: | ---: | ---: | --- |
| 32 | 4.10 ms | **1.71 ms** | 2.5 → 6.0 GB/s |
| 64 | 5.95 ms | **2.77 ms** | 3.3 → 7.1 GB/s |
| 128 | 10.01 ms | **5.76 ms** | 3.9 → 6.7 GB/s |
| 256 | 18.71 ms | **10.97 ms** | 4.1 → 7.0 GB/s |
| 512 | 37.02 ms | **20.88 ms** | 4.1 → 7.3 GB/s |

同一次调用在 RC 板上慢约 1.8×、带宽低 40%——这就是"共享内存缺陷"的量化后果，
也说明**之前基于 RC 板测得的绝对时延偏低估计了硬件能力**（相对比较仍然有效）。

## 算子级分解（分析脚本输出：[op_report.md](op_report.md)）

每迭代（= 一次稀疏 GEMM 调用）设备侧合计 **2.416 ms**：

| 算子 | 占比 | 判定 |
| --- | ---: | --- |
| `GatherV2` | **56.2%** | **scalar-bound**（标量 0.977 / 1.358 ms） |
| `BatchMatMulV2` | 43.8% | 大 shape **cube-bound 94%**（健康）；小 shape mem-bound；最小 shape 走 vec-path |

即：**这条 GEMM 的瓶颈不是矩阵乘，而是 `Gather` 的标量寻址**——与"按 8192 行分块 +
索引表"的实现方式直接相关。矩阵乘在最大 shape 上 cube 利用率 94%，已接近健康上限。

## 关键发现：算子级 profiling 只看到 1/3 的成本

同一次 c512 调用：**墙钟 20.88 ms**，而 `ModelExecute` 只报 **6.5 ms**（= Gather 2.9 + MatMul 3.4）。
缺口 ~14 ms 正是**每调用上传 151 MB 特征表**（≈11 GB/s）。

而 `api_statistic` 里 `InputCopy` 均值只有 **2.78 µs**——我们那次 `acl.rt.memcpy` 没有被归到任何
host API 项上。也就是说：

* `op_summary`（设备算子）看不到这次搬运；
* `api_statistic`（host API）也没捕获它。

**结论**：只做算子级分析会把这次调用的成本低估约 2/3。这也正好解释了为什么
"同一 conv 的多块不重复传表"（[基线 v2](../baseline/v2/README.md) 的改动之一）能直接省 28%——
它削的就是这块被 profiling 漏掉的搬运。

## 下一步（按证据排序）

1. **让特征表常驻设备**：现在每次 conv 仍上传一次（c512 时 151 MB）。若按层缓存、只首次上传，
   c512 单次可从 20.9 ms 降到 6.5 ms 量级。
2. **`Gather` 的标量寻址**：56% 且 scalar-bound。表越小、越连续，标量开销越低——
   与第 1 条同源，可一起做。
3. 以上都只影响**单次调用**；整个细化的 70.7 s 主要由**主机侧索引构造**占据（本采集不包含它），
   要定位那部分需要 function-level 采集（`--sys-cpu-profiling`）跑完整 refiner。

## 复现

```bash
# 健康机上（容器内）
msprof --output=/work/prof_sp --ai-core=on \
  python3 npu_om/tools/bench_sparse_gemm.py --om-dir /work/om_sparse --table-rows 147457 --runs 10
# 本地分析（skill 脚本）
python3 <skill>/scripts/analyze_op_profile.py --prof <PROF_xxx> --out op_report.md --top 15
```
