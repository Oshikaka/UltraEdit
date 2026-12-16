"""``xformers.ops`` stand-in: block-diagonal memory-efficient attention on top of PyTorch SDPA."""
import torch
import torch.nn.functional as F


class _BlockDiagonalMask:
    def __init__(self, q_seqlen, kv_seqlen):
        self.q_seqlen = [int(s) for s in q_seqlen]
        self.kv_seqlen = [int(s) for s in (kv_seqlen if kv_seqlen is not None else q_seqlen)]

    @classmethod
    def from_seqlens(cls, q_seqlen, kv_seqlen=None):
        return cls(q_seqlen, kv_seqlen)


class fmha:
    BlockDiagonalMask = _BlockDiagonalMask


def _sdpa(q, k, v, mask=None):
    """q, k, v (B, L, H, C) -> (B, L, H, C)."""
    q, k, v = (t.permute(0, 2, 1, 3).contiguous() for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).permute(0, 2, 1, 3)


def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, scale=None, op=None):
    if attn_bias is None:
        return _sdpa(q, k, v)
    assert isinstance(attn_bias, _BlockDiagonalMask) and q.shape[0] == 1
    qs, ks = attn_bias.q_seqlen, attn_bias.kv_seqlen
    out = torch.empty(q.shape[:3] + (v.shape[-1],), dtype=q.dtype, device=q.device)
    if len(set(qs)) == 1 and len(set(ks)) == 1:      # equal lengths: one batch
        n, lq, lk = len(qs), qs[0], ks[0]
        o = _sdpa(q[0].reshape(n, lq, *q.shape[2:]), k[0].reshape(n, lk, *k.shape[2:]), v[0].reshape(n, lk, *v.shape[2:]))
        return o.reshape(1, n * lq, *o.shape[2:])
    if len(qs) <= 8:                                   # few segments (guidance pair, small batch): one by one
        oq = ok = 0
        for a, b in zip(qs, ks):
            out[:, oq:oq + a] = _sdpa(q[:, oq:oq + a], k[:, ok:ok + b], v[:, ok:ok + b])
            oq += a
            ok += b
        return out
    # many segments (Swin windows): group by length, pad into batches and mask the padded keys;
    # at most ~64M attention entries per batch
    assert qs == ks, "the padded path assumes self-attention"
    dev = q.device
    lens = torch.tensor(qs, device=dev)
    starts = torch.cumsum(lens, 0) - lens
    order = torch.argsort(lens, descending=True)
    H = q.shape[2]
    i = 0
    while i < len(qs):
        L = int(lens[order[i]])
        nb = max(1, min(len(qs) - i, (64 * 2 ** 20) // max(1, H * L * L)))
        sel = order[i:i + nb]
        ar = torch.arange(L, device=dev)
        valid = ar[None] < lens[sel][:, None]                         # (nb, L)
        gidx = (starts[sel][:, None] + ar[None]).clamp(max=q.shape[1] - 1)
        qq, kk, vv = q[0][gidx], k[0][gidx], v[0][gidx]               # (nb, L, H, C)
        mask = valid[:, None, None, :]                                # (nb, 1, 1, L)
        o = _sdpa(qq, kk, vv, mask)
        out[0, gidx[valid]] = o[valid]
        i += nb
    return out
