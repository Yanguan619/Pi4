"""Replace F.scaled_dot_product_attention with the chunked explicit form.

Why: on Ascend 310P the default SDPA path fails (``can not cast format when
output is input`` / ``ERR01007``), and the ATC graphs need an explicit
``QK -> softmax -> PV`` structure anyway (see docs/npu-ada).  The substitution
is applied at export time so the ONNX graph contains no fused attention, and
at run time by the CPU reference so both sides compute the same formula.

Numerics follow the recorded adaptation: chunked along Q (256 tokens), QK and
PV matmuls in the *model* dtype (fp16 under autocast), softmax always in FP32.
"""

from __future__ import annotations

import math

import torch

CHUNK = 256
_MATMUL_DTYPE = None


def sdpa_chunked(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
    *,
    chunk=CHUNK,
    matmul_dtype=None,
):
    if attn_mask is not None or is_causal or dropout_p:
        raise NotImplementedError(
            "pi4 uses unmasked attention only; this port does not implement "
            "masked/causal/dropout variants"
        )
    if enable_gqa:
        raise NotImplementedError("GQA is not used by pi4")

    head_dim = query.shape[-1]
    scale = scale if scale is not None else 1.0 / math.sqrt(head_dim)
    token_count = query.shape[-2]
    outputs = []
    for start in range(0, token_count, chunk):
        stop = min(start + chunk, token_count)
        q = query[..., start:stop, :]
        if matmul_dtype is None:
            # plain path: FP32 scores/softmax
            scores = torch.matmul(q.float(), key.float().transpose(-1, -2))
            probabilities = torch.softmax(scores * scale, dim=-1)
            outputs.append(torch.matmul(probabilities.to(value.dtype), value))
        else:
            # autocast path: matmuls in model dtype, softmax in FP32
            scores = torch.matmul(
                q.to(matmul_dtype), key.to(matmul_dtype).transpose(-1, -2)
            )
            probabilities = torch.softmax(scores.float() * scale, dim=-1)
            outputs.append(
                torch.matmul(probabilities.to(matmul_dtype), value.to(matmul_dtype))
            )
    return torch.cat(outputs, dim=-2)


def install(chunk=CHUNK, matmul_dtype=None):
    """Patch the functional entry.

    ``matmul_dtype=torch.float16`` yields the autocast-style graph (fp16 GEMMs,
    fp32 softmax); ``None`` gives the plain FP32 form.
    """
    global CHUNK, _MATMUL_DTYPE
    CHUNK = chunk
    _MATMUL_DTYPE = matmul_dtype

    def wrapper(*args, **kwargs):
        kwargs.setdefault("chunk", chunk)
        kwargs.setdefault("matmul_dtype", matmul_dtype)
        return sdpa_chunked(*args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = wrapper
    return wrapper
