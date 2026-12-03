# AGENTS.md

给在本仓干活的人和 agent。只写**不写下来就会踩坑**的东西；写代码的规范看代码本身。

## 310P 环境：两个容器，别混用

| 容器 | 用途 | 镜像 | torch / torch_npu |
| --- | --- | --- | --- |
| `pi4prof` | torch-npu 推理：`example.py --device npu`、`bench.py` | `ascend-inference:latest` | 2.7.1 / 2.7.1 |
| `pi4om` | OM / ACL 链路：`npu_om/` 全部脚本 | `om-310p:cann9.1.0` | 2.9.0+cpu / 2.9.0.post2.dev |

两边的 CANN（9.0.0 vs 9.0.T3）和 torch 版本都不同，**耗时不能跨容器比较**；数值语义一致。

### pi4prof（torch-npu 推理）

```bash
docker run -d --name pi4prof --privileged \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /data1/pi4prof:/work -w /work \
  ascend-inference:latest sleep infinity
```

- 宿主机 `/data1/pi4prof` **就是**容器里的 `/work`（bind mount）：改代码直接改宿主目录，`docker cp` 也写到这里。
- 权重 `/work/weights.safetensors`（794 MB / 607 张量），宿主机同一份在 `/data1/pi4prof/weights.safetensors`。
- CANN 的 `PATH` / `LD_LIBRARY_PATH` / `PYTHONPATH` 已烘进镜像，不用 source 脚本。

### pi4om（OM / ATC，宿主机执行）

```bash
#!/bin/bash
# 重建本移植的构建/运行环境（唯一真相源是镜像 digest，不是 pip 版本列表）
#
# 板子：Ascend 310P7 RC（10.26.x 内网那类设备同样适用），无外网。
# 镜像 om-310p:cann9.1.0 = sha256:620a5b86bd2f130da4291514bf97605809f6f09d980c3cee0d98936b62d0b889
#
# 用法：宿主机上 bash env_setup.sh（要求该镜像已在本机）
set -euo pipefail

IMAGE="om-310p:cann9.1.0"
DIGEST="sha256:620a5b86bd2f130da4291514bf97605809f6f09d980c3cee0d98936b62d0b889"
NAME="pi4om"
WORK="${WORK:-/data/pi4om}"          # 宿主机上放代码/权重/OM 的目录

actual=$(docker image inspect -f '{{.Id}}' "$IMAGE")
if [ "$actual" != "$DIGEST" ]; then
  echo "WARN: 镜像 digest 与记录不同" >&2
  echo "  recorded: $DIGEST" >&2
  echo "  actual  : $actual" >&2
  echo "  继续前请确认是预期升级，并重出验证报告" >&2
fi

mkdir -p "$WORK"
docker rm -f "$NAME" >/dev/null 2>&1 || true

# 设备/挂载照抄该板上已在跑的工作容器（vllm-delivery），这套配方才不会被 ACL 挂死：
# 缺 /dev/user_config 或 /var/slogd 时，acl.init() 会静默卡在 hrtimer_nanosleep。
docker run -d --name "$NAME" --privileged --net=host \
  --device=/dev/davinci0 --device=/dev/davinci_manager \
  --device=/dev/ascend_manager --device=/dev/user_config \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /var/slogd:/var/slogd -v /etc/slog.conf:/etc/slog.conf:ro \
  -v /etc/hdcBasic.cfg:/etc/hdcBasic.cfg:ro -v /etc/sys_version.conf:/etc/sys_version.conf:ro \
  -v /var/dmp_daemon:/var/dmp_daemon \
  -v /usr/lib64/libmmpa.so:/usr/lib64/libmmpa.so:ro \
  -v /usr/lib64/libyaml-0.so.2.0.9:/usr/lib64/libyaml-0.so.2:ro \
  -v "$WORK":/work -w /work "$IMAGE" sleep infinity

# 容器内环境（追加，绝不覆盖 PYTHONPATH：覆盖会让 ATC 报 EC0010 No module named 'tbe'）
cat > "$WORK/env.sh" <<'ENV'
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:/usr/local/dcmi:$LD_LIBRARY_PATH
export PATH=/usr/local/sbin:/usr/local/Ascend/ascend-toolkit/latest/bin:$PATH
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export PYTHONPATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:$PYTHONPATH
export SOC_VERSION=ascend310p3
# 镜像里 torch 默认 autoload torch_npu；设备节点缺失时 import 会挂死，OM 路径也不需要它
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONUNBUFFERED=1
ENV

docker exec "$NAME" bash -c 'source /work/env.sh; python3 -c "import torch,acl;print(\"torch\",torch.__version__,\"acl ok\")'
echo "OK: $NAME 就绪，环境在 $WORK/env.sh"
```

## 四个已知坑

1. **`PYTHONPATH` 只能追加**。覆盖会让 ATC 报 `EC0010 No module named 'tbe'`；缺 `/dev/user_config`、`/var/slogd`、`/var/dmp_daemon` 时 `acl.init()` 会静默卡在 `hrtimer_nanosleep`（不是崩溃，是等到超时）。
2. **`torch_npu.contrib.transfer_to_npu` 不伪装 device 类型**。它只把"怎么要设备"（`.cuda()`、`torch.cuda.*`、`autocast("cuda")`）重定向到 NPU，实测 `torch.zeros(1, device="cuda").device.type == "npu"`。所以任何 `device.type != "cuda"` 的字符串判断都要一起放宽，否则一进 `Pi4.forward` 就 raise。
3. **310P 的 npu autocast 只支持 float16**。写 `bfloat16` 会打一条 warning 后静默 disable、回落 fp32 —— 看着能跑，但没有加速。
4. **发布权重只有几何分支**（混合 fp16/fp32，`patch_embed` 是 Half，没有 motion_decoder/tracker/motion_mask）。`from_pretrained(strict=True)` 必失败；要走 `strict=False` + 丢弃 motion 分支 + `model.float()`，否则 `.to(device)` 会报 `Cannot copy out of meta tensor`。

## 冒烟与基准

```bash
cd /work
python3 -m flex_gemm_npu.kernels.torch.selfcheck        # 5 项独立 oracle
python3 npu_om/tools/check_index_equivalence.py         # 与慢速字典版逐位对拍
python3 example.py x.png --weights /work/weights.safetensors \
    --output /work/out --device npu --max-size 512
python3 bench.py --weights /work/weights.safetensors --image x.png \
    --max-size 512 --warmup 2 --steps 3 --out prof_run   # torch_npu.profiler，Level1
```
