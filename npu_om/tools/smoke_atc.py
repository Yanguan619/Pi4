"""Toolchain smoke test: ONNX -> ATC -> .om -> ACL inference -> numpy compare.

Purpose: prove, on this specific board, that
  1. ATC can compile for the board's SoC,
  2. an offline model loads through pyACL,
  3. inference output matches a CPU numpy reference.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OUT = Path("/work/omtest")
SOCs = ["Ascend310P1", "Ascend310P3", "Ascend310P7"]
ACL_DTYPE = {0: np.float32, 1: np.float16, 3: np.int32, 9: np.int64}


def parse_dims(value):
    """pyACL returns (info_dict, ret) where info_dict['dims'] holds the shape."""
    if isinstance(value, tuple):
        value = value[0]
    if isinstance(value, dict):
        value = value.get("dims", [])
    return [int(d) for d in value]


def build_onnx():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 64)).astype(np.float16)
    x = rng.standard_normal((1, 64)).astype(np.float16)
    node = helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")
    graph = helper.make_graph(
        [node],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT16, [1, 64])],
        [numpy_helper.from_array(w, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    path = OUT / "tiny.onnx"
    onnx.save(model, str(path))
    # reference computed in fp32 from the fp16 operands (same as device math)
    return path, x, w


def compile_om(onnx_path, soc):
    out = OUT / f"tiny_{soc}"
    cmd = [
        "atc",
        f"--model={onnx_path}",
        "--framework=5",
        f"--output={out}",
        f"--soc_version={soc}",
        "--input_shape=x:1,64",
        "--log=error",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    om = Path(str(out) + ".om")
    ok = proc.returncode == 0 and om.is_file()
    print(f"[ATC] {soc}: ok={ok} rc={proc.returncode}")
    if not ok:
        tail = (proc.stdout or "")[-1500:] + (proc.stderr or "")[-1500:]
        print(tail)
    return om if ok else None


def run_om(om_path, feed):
    import acl

    def check(ret, what):
        code = ret[-1] if isinstance(ret, tuple) else ret
        if code != 0:
            raise RuntimeError(f"{what} -> ret={code}")
        return ret[0] if isinstance(ret, tuple) else None

    check(acl.init(), "acl.init")
    check(acl.rt.set_device(0), "set_device")
    model_id, ret = acl.mdl.load_from_file(str(om_path))
    if ret != 0:
        raise RuntimeError(f"load_from_file ret={ret}")
    desc = acl.mdl.create_desc()
    check(acl.mdl.get_desc(desc, int(model_id)), "get_desc")
    n_in = acl.mdl.get_num_inputs(desc)
    n_out = acl.mdl.get_num_outputs(desc)
    print(f"[ACL] inputs={n_in} outputs={n_out}")

    in_bufs, out_bufs = [], []
    for i in range(n_in):
        size = acl.mdl.get_input_size_by_index(desc, i)
        dims = acl.mdl.get_input_dims(desc, i)
        dtype = acl.mdl.get_input_data_type(desc, i)
        print(f"  in[{i}] name={acl.mdl.get_input_name_by_index(desc, i)} "
              f"dims={dims} acl_dtype={dtype} size={size}")
        ptr, _ = acl.rt.malloc(size, 0)
        in_bufs.append((ptr, size, parse_dims(dims)))
    for i in range(n_out):
        size = acl.mdl.get_output_size_by_index(desc, i)
        dims = acl.mdl.get_output_dims(desc, i)
        dtype = acl.mdl.get_output_data_type(desc, i)
        print(f"  out[{i}] name={acl.mdl.get_output_name_by_index(desc, i)} "
              f"dims={dims} acl_dtype={dtype} size={size}")
        ptr, _ = acl.rt.malloc(size, 0)
        out_bufs.append((ptr, size, parse_dims(dims), dtype, i))

    in_ds = acl.mdl.create_dataset()
    for ptr, size, _ in in_bufs:
        acl.mdl.add_dataset_buffer(in_ds, acl.create_data_buffer(ptr, size))
    out_ds = acl.mdl.create_dataset()
    for ptr, size, *_ in out_bufs:
        acl.mdl.add_dataset_buffer(out_ds, acl.create_data_buffer(ptr, size))

    arr = np.ascontiguousarray(feed)
    ptr, size, _ = in_bufs[0]
    if arr.nbytes != size:
        raise RuntimeError(f"feed {arr.dtype}{arr.shape}={arr.nbytes}B != {size}B")
    check(acl.rt.memcpy(ptr, size, arr.ctypes.data, size, 1), "memcpy H2D")

    check(acl.mdl.execute(int(model_id), in_ds, out_ds), "execute")

    results = []
    for ptr, size, dims, dtype, idx in out_bufs:
        shape = [int(d) for d in dims]
        dst = np.empty(shape, dtype=ACL_DTYPE.get(dtype, np.float32))
        check(acl.rt.memcpy(dst.ctypes.data, size, ptr, size, 2), "memcpy D2H")
        results.append(dst)
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    onnx_path, x, w = build_onnx()
    print(f"[ONNX] {onnx_path} x={x.shape} w={w.shape}")
    ref = (x.astype(np.float32) @ w.astype(np.float32))
    print(f"[REF ] {ref.ravel()[:4]}")

    om_for_run = None
    reuse = OUT / "tiny_Ascend310P1.om"
    if os.environ.get("SKIP_ATC") and reuse.is_file():
        print("[ATC] skipped, reusing", reuse)
        om_for_run = ("Ascend310P1", reuse)
    else:
        for soc in SOCs:
            om = compile_om(onnx_path, soc)
            if om and om_for_run is None:
                om_for_run = (soc, om)
    if om_for_run is None:
        print("SMOKE_FAIL: no SoC compiled")
        return 1
    soc, om = om_for_run
    print(f"[RUN ] {soc} {om}")
    outs = run_om(om, x)
    got = outs[0].astype(np.float32)
    err = np.abs(got - ref).max()
    rel = err / (np.abs(ref).max() + 1e-9)
    print(f"[CMP ] max_abs_err={err:.5f} rel={rel:.5f}")
    print("SMOKE_OK" if rel < 2e-2 else "SMOKE_NUMERIC_MISMATCH")
    return 0


if __name__ == "__main__":
    sys.exit(main())
