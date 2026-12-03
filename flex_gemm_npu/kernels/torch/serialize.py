"""Torch-native stand-in for ``kernels/cuda/serialize``.

Transcribed from ``serialize/utils.h`` / ``z_order.h`` / ``hilbert.h``: the
bit-twiddling helpers and the Hilbert state machine are line for line, just
vectorised over the batch axis.  ``bit_length`` is the per-axis resolution,
exactly as the CUDA API takes it; coordinates must fit in it.

Arithmetic is int64 (the helpers carry 64-bit masks), so the 32-bit dtypes are
reinterpreted on the way in and truncated on the way out, as the CUDA wrappers
do with their ``int32``/``int64`` buffers.
"""

import torch

__all__ = [
    "expand_bits",
    "extract_bits",
    "hilbert_decode",
    "hilbert_encode",
    "z_order_decode",
    "z_order_encode",
]


def expand_bits(v, bits):
    """Insert two zero bits after each of the first ``bits/3`` bits (Morton)."""
    if bits == 32:
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        return (v | (v << 2)) & 0x09249249
    v = (v | (v << 32)) & 0x001F00000000FFFF
    v = (v | (v << 16)) & 0x001F0000FF0000FF
    v = (v | (v << 8)) & 0x100F00F00F00F00F
    v = (v | (v << 4)) & 0x10C30C30C30C30C3
    return (v | (v << 2)) & 0x1249249249249249


def extract_bits(v, bits):
    """Inverse of :func:`expand_bits`."""
    if bits == 32:
        v = v & 0x09249249
        v = (v ^ (v >> 2)) & 0x030C30C3
        v = (v ^ (v >> 4)) & 0x0300F00F
        v = (v ^ (v >> 8)) & 0x030000FF
        return (v ^ (v >> 16)) & 0x000003FF
    v = v & 0x1249249249249249
    v = (v ^ (v >> 2)) & 0x10C30C30C30C30C3
    v = (v ^ (v >> 4)) & 0x100F00F00F00F00F
    v = (v ^ (v >> 8)) & 0x001F0000FF0000FF
    v = (v ^ (v >> 16)) & 0x001F00000000FFFF
    return (v ^ (v >> 32)) & 0x00000000001FFFFF


def _split(code, bit_length, bits):
    """Split a serialized code into its batch and 3-axis fields."""
    code = code.to(torch.int64)
    if bits == 32:
        code = code & 0xFFFFFFFF
    batch = (code >> (3 * bit_length)) & ((1 << (bits - 3 * bit_length)) - 1)
    spatial = code & ((1 << (3 * bit_length)) - 1)
    return batch, spatial


def z_order_encode(coords, bit_length, dtype=torch.int64):
    """``(N, 4)`` b/x/y/z -> ``(N,)`` Z-order code, batch bits on top."""
    bits = 32 if dtype == torch.int32 else 64
    coords = coords.to(torch.int64)
    b, x, y, z = (coords[:, i] for i in range(4))
    code = expand_bits(x, bits) * 4 + expand_bits(y, bits) * 2 + expand_bits(z, bits)
    code = (code & ((1 << (3 * bit_length)) - 1)) | (b << (3 * bit_length))
    return code.to(dtype)


def z_order_decode(codes, bit_length):
    """``(N,)`` Z-order code -> ``(N, 4)`` int32 b/x/y/z."""
    bits = 32 if codes.dtype == torch.int32 else 64
    batch, spatial = _split(codes, bit_length, bits)
    return torch.stack(
        (
            batch,
            extract_bits(spatial >> 2, bits),
            extract_bits(spatial >> 1, bits),
            extract_bits(spatial, bits),
        ),
        dim=1,
    ).to(torch.int32)


def hilbert_encode(coords, bit_length, dtype=torch.int64):
    """``(N, 4)`` b/x/y/z -> ``(N,)`` Hilbert code, batch bits on top."""
    bits = 32 if dtype == torch.int32 else 64
    coords = coords.to(torch.int64)
    b = coords[:, 0]
    point = [coords[:, i].clone() for i in (1, 2, 3)]
    zero = torch.zeros_like(point[0])

    top = 1 << (bit_length - 1)
    q = top
    while q > 1:                                     # inverse undo excess work
        mask = q - 1
        for i in range(3):
            hit = (point[i] & q) != 0
            other = (point[0] ^ point[i]) & mask     # read before the update
            point[0] = point[0] ^ torch.where(hit, torch.full_like(zero, mask), other)
            point[i] = point[i] ^ torch.where(hit, zero, other)
        q >>= 1

    for i in (1, 2):                                 # gray encode
        point[i] = point[i] ^ point[i - 1]
    flip = zero
    q = top
    while q > 1:
        flip = flip ^ torch.where((point[2] & q) != 0, torch.full_like(zero, q - 1), zero)
        q >>= 1
    for i in range(3):
        point[i] = point[i] ^ flip

    code = (
        expand_bits(point[0], bits) * 4
        + expand_bits(point[1], bits) * 2
        + expand_bits(point[2], bits)
    )
    code = (code & ((1 << (3 * bit_length)) - 1)) | (b << (3 * bit_length))
    return code.to(dtype)


def hilbert_decode(codes, bit_length):
    """``(N,)`` Hilbert code -> ``(N, 4)`` int32 b/x/y/z."""
    bits = 32 if codes.dtype == torch.int32 else 64
    batch, spatial = _split(codes, bit_length, bits)
    point = [
        extract_bits(spatial >> 2, bits),
        extract_bits(spatial >> 1, bits),
        extract_bits(spatial, bits),
    ]
    zero = torch.zeros_like(point[0])
    top = 1 << bit_length

    carry = point[2] >> 1                            # gray decode H ^ (H >> 1)
    for i in (2, 1):
        point[i] = point[i] ^ point[i - 1]
    point[0] = point[0] ^ carry

    q = 2                                            # undo excess work
    while q != top:
        mask = q - 1
        for i in (2, 1, 0):
            hit = (point[i] & q) != 0
            other = (point[0] ^ point[i]) & mask
            point[0] = point[0] ^ torch.where(hit, torch.full_like(zero, mask), other)
            point[i] = point[i] ^ torch.where(hit, zero, other)
        q <<= 1

    return torch.stack((batch, *point), dim=1).to(torch.int32)
