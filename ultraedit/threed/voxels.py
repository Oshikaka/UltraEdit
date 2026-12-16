"""Helpers on sparse voxel coordinates (N, 4) = [batch, x, y, z] of TRELLIS's 64^3 grid."""
import torch


def neighbor_table(indices, k, cache=None):
    """indices (N, 4) int -> (k^3, N) long: the row of each neighbor at offset (dx, dy, dz) (-1 where there is none),
    offsets in lexicographic order. Cached in ``cache`` per coordinate tensor."""
    key = ("subm", indices.data_ptr(), indices.shape[0], k)
    if cache is not None and key in cache:
        return cache[key]
    idx = indices.long()
    r = k // 2
    lo = idx[:, 1:].min(0).values - r
    ext = idx[:, 1:].max(0).values + r - lo + 1

    def enc(c):
        c = c - torch.cat([torch.zeros(1, dtype=lo.dtype, device=lo.device), lo])
        return ((c[:, 0] * ext[0] + c[:, 1]) * ext[1] + c[:, 2]) * ext[2] + c[:, 3]

    keys = enc(idx)
    order = torch.argsort(keys)
    sk = keys[order]
    rng = torch.arange(-r, r + 1, device=idx.device)
    offs = torch.stack(torch.meshgrid(rng, rng, rng, indexing="ij"), -1).reshape(-1, 3)
    table = torch.empty(offs.shape[0], idx.shape[0], dtype=torch.long, device=idx.device)
    for j, o in enumerate(offs):
        q = idx.clone()
        q[:, 1:] += o
        qk = enc(q)
        pos = torch.searchsorted(sk, qk).clamp(max=sk.numel() - 1)
        hit = sk[pos] == qk
        table[j] = torch.where(hit, order[pos], torch.full_like(pos, -1))
    if cache is not None:
        cache[key] = table
    return table


def match_coords(c_tar, c_src):
    """Row of each target voxel in the source coordinates (-1 for voxels the source does not have)."""
    enc = lambda c: ((c[:, 1].long() * 64 + c[:, 2].long()) * 64 + c[:, 3].long())  # noqa: E731
    ks, kt = enc(c_src), enc(c_tar)
    order = torch.argsort(ks)
    sk = ks[order]
    pos = torch.searchsorted(sk, kt).clamp(max=sk.numel() - 1)
    hit = sk[pos] == kt
    return torch.where(hit, order[pos], torch.full_like(pos, -1))


def sparse_pool3(coords):
    """3 x 3 x 3 neighborhood mean over the active voxels. Returns f(x (N, 1)) -> (N, 1)."""
    table = neighbor_table(coords, 3, {})
    valid = (table >= 0).float()
    cnt = valid.sum(0).clamp_min(1)

    def f(x):
        xz = torch.cat([x[:, 0], x.new_zeros(1)])
        g = xz[torch.where(table >= 0, table, torch.full_like(table, x.shape[0]))]
        return ((g * valid).sum(0) / cnt)[:, None]
    return f


def occupancy16(coords):
    """(N, 4) voxel coordinates on the 64^3 grid -> (16, 16, 16) bool: which structure tokens contain a voxel."""
    occ = torch.zeros(16, 16, 16, dtype=torch.bool, device=coords.device)
    c = coords[:, 1:].long() // 4
    occ[c[:, 0], c[:, 1], c[:, 2]] = True
    return occ


def lift(R16, coords):
    """(16, 16, 16) map -> (N, 1) on the voxels ``coords`` of the 64^3 grid."""
    c = coords[:, 1:].long() // 4
    return R16.float().reshape(16, 16, 16)[c[:, 0], c[:, 1], c[:, 2]][:, None]
