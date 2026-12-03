"""Assert the torch kernels against independent oracles.

Run ``python -m flex_gemm_npu.kernels.torch.selfcheck``.  Every check compares
against something written differently on purpose -- a dict, a Python bit loop,
a corner-by-corner sum -- so a shared mistake cannot cancel out.
"""

import sys

import torch

from . import grid_sample, hash, nn, serialize, spconv


def check_hash():
    g = torch.Generator().manual_seed(0)
    keys = torch.randint(0, 40, (300,), generator=g)
    table = hash.HashMap(keys)
    expect = {}
    for i, k in enumerate(keys.tolist()):
        expect.setdefault(k, i)
    got = table.lookup(torch.arange(-5, 45))
    want = torch.tensor([expect.get(k, -1) for k in range(-5, 45)])
    assert len(table) == len(expect), (len(table), len(expect))
    assert torch.equal(got, want), (got, want)
    return f"HashMap {len(table)} keys"


def check_serialize():
    g = torch.Generator().manual_seed(1)
    coords = torch.stack(
        (torch.randint(0, 2, (500,), generator=g),
         torch.randint(0, 1024, (500,), generator=g),
         torch.randint(0, 1024, (500,), generator=g),
         torch.randint(0, 1024, (500,), generator=g)), dim=1,
    ).to(torch.int32)

    for bits in (32, 64):
        dtype = torch.int64 if bits == 64 else torch.int32
        code = serialize.z_order_encode(coords, 10, dtype=dtype)
        back = serialize.z_order_decode(code, 10)
        assert torch.equal(back, coords), f"z_order roundtrip ({bits}-bit)"

    # independent interleave: batch above bit 3L, bit i of x/y/z at 3i+2 / 3i+1 / 3i
    batch, x, y, z = (coords[:50, i].tolist() for i in range(4))
    want = []
    for bi, xi, yi, zi in zip(batch, x, y, z):
        word = bi << 30
        for bit in range(10):
            word |= ((xi >> bit) & 1) << (3 * bit + 2)
            word |= ((yi >> bit) & 1) << (3 * bit + 1)
            word |= ((zi >> bit) & 1) << (3 * bit)
        want.append(word)
    got = serialize.z_order_encode(coords[:50], 10).tolist()
    assert got == want, "z_order vs independent interleave"
    assert torch.equal(serialize.z_order_decode(torch.tensor(want), 10), coords[:50])

    cube = torch.tensor(
        [(0, x, y, z) for x in range(8) for y in range(8) for z in range(8)], dtype=torch.int32
    )
    for encode, decode, name in (
        (serialize.z_order_encode, serialize.z_order_decode, "z_order"),
        (serialize.hilbert_encode, serialize.hilbert_decode, "hilbert"),
    ):
        code = encode(cube, 3)
        assert torch.equal(decode(code, 3), cube), f"{name} roundtrip on 8^3"
        assert code.unique().numel() == cube.shape[0], f"{name} is not a bijection"
    return "z_order + hilbert: roundtrip, bijection, interleave"


def check_spconv():
    g = torch.Generator().manual_seed(2)
    rows, cols = 9, 7
    coords = []
    for x in range(rows):
        for y in range(cols):
            if torch.rand((), generator=g) < 0.25:      # holes hit the -1 path
                continue
            coords.append((0, x, y, int(torch.randint(0, 5, (1,), generator=g))))
    coords = torch.tensor(coords, dtype=torch.int32)

    index = spconv.submanifold_neighbour_map(coords, (3, 3, 3), (1, 1, 1))
    offsets = spconv.make_kernel_delta((3, 3, 3), (1, 1, 1))
    delta = torch.zeros((offsets.shape[0], 4), dtype=torch.int64)
    delta[:, 1:] = offsets
    lookup = {tuple(row): i for i, row in enumerate(coords.tolist())}
    want = torch.tensor(
        [[lookup.get(tuple((coords[i] + delta[j]).tolist()), -1) for j in range(delta.shape[0])]
         for i in range(coords.shape[0])],
        dtype=torch.int64,
    )
    assert torch.equal(index, want), "submanifold neighbour map vs dict oracle"
    missing = int((index == -1).sum())
    assert 0 < missing < index.numel(), "case should exercise missing neighbours"
    return f"submanifold map {tuple(index.shape)}, {missing} absent taps"


def check_nn():
    g = torch.Generator().manual_seed(3)
    coords = torch.stack(
        (torch.zeros(120, dtype=torch.int32),
         torch.randint(0, 6, (120,), generator=g),
         torch.randint(0, 6, (120,), generator=g),
         torch.randint(0, 8, (120,), generator=g)), dim=1,
    ).to(torch.int32)
    coords = torch.unique(coords, dim=0, sorted=True)
    n = coords.shape[0]
    feats = torch.randn(n, 8, generator=g)
    weight = torch.randn(8, 3, 3, 3, 8, generator=g) * 0.1
    bias = torch.randn(8, generator=g) * 0.1

    index = spconv.submanifold_neighbour_map(coords)
    gathered = feats.index_select(0, index.reshape(-1).clamp_min(0))
    gathered = gathered.masked_fill((index == -1).reshape(-1, 1), 0.0)
    expect = torch.addmm(bias, gathered.reshape(n, 27 * 8), weight.reshape(8, -1).T)
    got = nn.submanifold_conv(feats, coords, weight, bias, index=index)
    assert torch.allclose(got, expect, atol=1e-6), (got - expect).abs().max()

    # chunking must not change the answer
    chunked = nn.submanifold_conv(feats, coords, weight, bias, max_rows=7)
    assert torch.allclose(chunked, got, atol=1e-6), "chunked matmul differs"

    pooled, pooled_coords = nn.sparse_pool(feats, coords, 2, 2, "mean")
    want_f, want_c = [], []
    for key in sorted({(int(c[0]), int(c[1]) // 2, int(c[2]) // 2, int(c[3]) // 2) for c in coords}):
        rows = [
            i for i, c in enumerate(coords.tolist())
            if (c[0], c[1] // 2, c[2] // 2, c[3] // 2) == key
        ]
        want_f.append(feats[rows].mean(0))
        want_c.append(key)
    assert torch.allclose(pooled, torch.stack(want_f), atol=1e-6), "pool mean"
    assert torch.equal(pooled_coords, torch.tensor(want_c, dtype=torch.int32)), "pool coords"

    up = nn.sparse_upsample(pooled, pooled_coords, coords, 2)
    want_up = torch.stack([
        pooled[want_c.index((int(c[0]), int(c[1]) // 2, int(c[2]) // 2, int(c[3]) // 2))]
        for c in coords.tolist()
    ])
    assert torch.allclose(up, want_up, atol=1e-7), "upsample parent"
    return "conv / chunked conv / pool / upsample"


def check_grid_sample():
    W, H, D = 8, 6, 5
    coords = torch.tensor(
        [(b, x, y, z) for b in range(2) for x in range(W) for y in range(H) for z in range(D)],
        dtype=torch.int32,
    )
    g = torch.Generator().manual_seed(4)
    grid = torch.stack(
        (torch.rand(40, generator=g) * (W - 1),
         torch.rand(40, generator=g) * (H - 1),
         torch.rand(40, generator=g) * (D - 1)), dim=1,
    ).reshape(2, 20, 3)

    got = grid_sample.grid_sample_nearest_neighbour_map(coords, grid, W, H, D)
    want = []
    for b in range(grid.shape[0]):
        for q in grid[b]:
            x, y, z = (int(qi + 0.5) // 1 for qi in q.tolist())
            inside = 0 <= x < W and 0 <= y < H and 0 <= z < D
            want.append((b * W * H * D + x * H * D + y * D + z) if inside else -1)
    assert torch.equal(got.reshape(-1), torch.tensor(want, dtype=torch.int32)), "nearest map"

    # a query on a voxel centre must land on that voxel with weight 1
    centre = torch.tensor([[[3.0, 2.0, 1.0]]])
    index, weight = grid_sample.grid_sample_trilinear_neighbour_map_weight(
        coords, centre, W, H, D
    )
    assert int(index[0, 0, 0]) == (0 * W * H * D + 3 * H * D + 2 * D + 1), index
    assert float(weight[0, 0, 0]) == 1.0 and float(weight.sum()) == 1.0, weight

    index, weight = grid_sample.grid_sample_trilinear_neighbour_map_weight(coords, grid, W, H, D)
    dense = torch.randn(2, 1, W, H, D, generator=g)
    sampled = (dense.reshape(-1)[index.reshape(-1).clamp_min(0)] * weight.reshape(-1))
    sampled = sampled.view(2, 20, 8).sum(-1)

    # independent oracle: enumerate the corners with the documented weights
    want = []
    for b in range(2):
        for q in grid[b].tolist():
            lo = [int(v // 1) for v in q]
            frac = [v - int(v // 1) for v in q]
            total = 0.0
            for v in range(8):
                bits = [(v >> k) & 1 for k in range(3)]
                corner = [lo[k] + bits[k] for k in range(3)]
                w = 1.0
                for k in range(3):
                    w *= frac[k] if bits[k] else 1.0 - frac[k]
                total += w * float(dense[b, 0, corner[0], corner[1], corner[2]])
            want.append(total)
    assert torch.allclose(sampled.reshape(-1), torch.tensor(want), atol=1e-5), (
        sampled.reshape(-1) - torch.tensor(want)
    ).abs().max()
    assert torch.allclose(weight.reshape(-1, 8).sum(-1), torch.ones(40), atol=1e-6), "weights sum to 1"
    return "nearest map, trilinear weights vs corner oracle + centre round-trip"


def main():
    checks = (check_hash, check_serialize, check_spconv, check_nn, check_grid_sample)
    for check in checks:
        print(f"[ok] {check.__name__}: {check()}")
    print("TORCH_KERNELS_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
