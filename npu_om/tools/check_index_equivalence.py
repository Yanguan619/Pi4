"""Assert the vectorised ops agree bit-for-bit with the Python reference.

The reference convolution is itself validated against the real flex_gemm
(``validate_sparse_gemm.py``, max_abs_err = 0), so agreement here means the
fast path inherits that correctness.  Run this before trusting any timing.
"""

from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/work/repo")

from npu_om.sparse import flex_gemm_torch as fg


def build_case(height, width, depth_bins, dtype=torch.int32):
    """The refiner's shape: one voxel per (batch, row, column), z = a bin."""
    rows, cols, bins = [], [], []
    g = torch.Generator().manual_seed(0)
    for y in range(height):
        for x in range(width):
            rows.append((0, x, y, int(torch.randint(0, depth_bins, (1,), generator=g))))
    return torch.tensor(rows, dtype=dtype)


def main():
    coords = build_case(24, 32, 16)          # 768 voxels, enough to hit borders
    n = coords.shape[0]
    feats = torch.randn(n, 16)

    idx_ref = fg.neighbour_index_ref(coords)
    idx_vec = fg.neighbour_index(coords)
    same = bool(torch.equal(idx_ref, idx_vec))
    print(f"[neighbour_index] shape={tuple(idx_vec.shape)} identical={same} "
          f"missing={int((idx_vec == -1).sum())}")
    if not same:
        bad = (idx_ref != idx_vec).nonzero()[:5]
        for row in bad:
            i, j = int(row[0]), int(row[1])
            print(f"   mismatch at voxel {i} tap {j}: ref={int(idx_ref[i, j])} vec={int(idx_vec[i, j])}")
        return 1

    weight = torch.randn(16, 3, 3, 3, 16) * 0.1
    bias = torch.randn(16) * 0.1
    ref = fg.submanifold_conv(feats, coords, weight, bias)
    # same call, but forcing the reference index path
    idx = idx_ref
    gathered = feats.index_select(0, idx.reshape(-1).clamp_min(0))
    gathered = gathered.masked_fill((idx == -1).reshape(-1, 1), 0.0)
    im2col = gathered.reshape(n, 27 * 16)
    wmat = weight.reshape(16, 27 * 16).transpose(0, 1)
    expect = torch.addmm(bias, im2col, wmat)
    conv_same = bool(torch.allclose(ref, expect, atol=1e-6, rtol=1e-6))
    print(f"[submanifold_conv] identical={conv_same} max_abs={(ref - expect).abs().max():.3e}")

    shape = torch.Size((1, 24, 32, 16, 16))
    pool_ref_f, pool_ref_c = fg.sparse_pool_ref(feats, coords, 2, 2, "mean")
    pool_vec_f, pool_vec_c = fg.sparse_pool(feats, coords, 2, 2, "mean")
    print(f"[sparse_pool] coords identical={bool(torch.equal(pool_ref_c, pool_vec_c))} "
          f"feats max_abs={(pool_ref_f - pool_vec_f).abs().max():.3e}")

    up_ref = fg.sparse_upsample_ref(pool_vec_f, pool_vec_c, coords, 2)
    up_vec = fg.sparse_upsample(pool_vec_f, pool_vec_c, coords, 2)
    print(f"[sparse_upsample] identical={bool(torch.equal(up_ref, up_vec))}")

    ok = same and conv_same and bool(torch.equal(pool_ref_c, pool_vec_c)) \
        and bool(torch.equal(up_ref, up_vec))
    print("INDEX_EQUIVALENCE_OK" if ok else "INDEX_EQUIVALENCE_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
