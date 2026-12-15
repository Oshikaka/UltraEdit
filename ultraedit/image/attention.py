"""Coupled K,V attention (symmetric sharing) and attention-map capture for the FLUX transformer.

Each step makes two transformer calls, source copy first, then target copy:
  * source copy (mode "record"): in the 13 position-insensitive blocks identified by FreeFlux (Wei et al., 2025), it
    records its own image K / V and attends to them with w-scaled rotary positions (symmetric: with equal inputs and
    prompts both copies compute the same attention);
  * target copy (mode "share"): in these blocks its queries attend to [target text keys, source image keys] with the
    same w-scaled positions; in all 57 blocks it also measures the edit magnitude
    m = cos(image outputs) / cos(text outputs) between the copies, which sets w for the next step
    (m > 1.0 -> w = 0, m < 0.9 -> w = 1, linear in between; w starts at 1). w is part of the trajectory state;
  * attention-map capture (ctrl.cap, used by the attention region): in each block, the softmax map from image tokens
    to selected text tokens, averaged per block group. Probe calls (modes "probe_src" / "probe_tar") are ordinary
    calls without sharing.

Numerical notes (do not change): q / k / v are made .contiguous() in the symmetric source branch (on ROCm, SDPA is
silently wrong when k and v have different strides); in the shared branch the keys / values come from torch.cat and
are already contiguous. ctrl.nfe counts transformer calls (bookkeeping only).
"""
import math

import torch
import torch.nn.functional as F
try:
    from diffusers.models.attention_processor import apply_rope
except ImportError as e:   # removed in later diffusers releases, together with the rotary-embedding format used here
    raise ImportError("ultraedit.image needs diffusers 0.30.x (see env/requirements/image.txt)") from e

# position-insensitive blocks (FreeFlux): double-stream block i -> i, single-stream block j -> 19 + j
SHARED_BLOCKS = frozenset({0, 7, 8, 9, 10, 18, 25, 28, 37, 42, 45, 50, 56})
N_DOUBLE = 19


class _Ctrl:
    """State shared by all attention processors of one transformer."""

    def __init__(self):
        self.mode = "off"         # off | record (source) | share (target) | probe_src | probe_tar
        self.queue = []           # modes of the next transformer calls (popped in order by the pre-hook)
        self.layers = SHARED_BLOCKS
        self.bank = {}            # block id -> source copy (K_img, V_img), before RoPE
        self.out_ref = {}         # block id -> source copy attention output (for the measurement)
        self.sims = []
        self.pe_cross = None      # rotary embedding of the w-scaled positions
        self.L_txt = 512
        # attention-map capture: None, or dict(tok={branch: text token indices}, n_valid=..., layers=None, acc={})
        self.cap = None
        self.nfe = 0              # number of transformer calls


_BRANCH = {"record": "src", "share": "tar", "probe_src": "src", "probe_tar": "tar"}


def _capture(c, gid, q, k, n_txt):
    """Attention map from image tokens to the selected text tokens in this block, accumulated into
    c.cap["acc"][(branch, block group)]: softmax over the valid text tokens of q_img . k_txt / sqrt(d) (the q / k
    actually used, after RoPE), averaged over heads."""
    cap = c.cap
    br = _BRANCH.get(c.mode)
    if cap is None or br is None or br not in cap["tok"]:
        return
    if cap.get("layers") is not None and gid not in cap["layers"]:
        return
    idx, nv = cap["tok"][br].to(q.device), int(cap["n_valid"][br])
    qi, kt = q[:1, :, n_txt:].float(), k[:1, :, :nv].float()
    p = (qi @ kt.transpose(-1, -2) / math.sqrt(qi.shape[-1])).softmax(-1)[..., idx].mean(1)[0]     # (N_img, n_idx)
    key = (br, "double" if gid < N_DOUBLE else "single")
    acc = cap["acc"].setdefault(key, [0.0, 0])
    acc[0], acc[1] = acc[0] + p, acc[1] + 1


class CoupledProcessor:
    """Replaces FluxAttnProcessor2_0 (double-stream) and FluxSingleAttnProcessor2_0 (single-stream)."""

    def __init__(self, ctrl, gid, double):
        self.ctrl, self.gid, self.double = ctrl, gid, double

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        c = self.ctrl
        B = hidden_states.shape[0]
        q, k, v = attn.to_q(hidden_states), attn.to_k(hidden_states), attn.to_v(hidden_states)
        hd = k.shape[-1] // attn.heads
        q = q.view(B, -1, attn.heads, hd).transpose(1, 2)
        k = k.view(B, -1, attn.heads, hd).transpose(1, 2)
        v = v.view(B, -1, attn.heads, hd).transpose(1, 2)
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        if self.double:
            eq = attn.add_q_proj(encoder_hidden_states).view(B, -1, attn.heads, hd).transpose(1, 2)
            ek = attn.add_k_proj(encoder_hidden_states).view(B, -1, attn.heads, hd).transpose(1, 2)
            ev = attn.add_v_proj(encoder_hidden_states).view(B, -1, attn.heads, hd).transpose(1, 2)
            if attn.norm_added_q is not None:
                eq = attn.norm_added_q(eq)
            if attn.norm_added_k is not None:
                ek = attn.norm_added_k(ek)
            q, k, v = torch.cat([eq, q], dim=2), torch.cat([ek, k], dim=2), torch.cat([ev, v], dim=2)
            n_txt = ek.shape[2]
        else:
            n_txt = c.L_txt
        shared = c.mode == "share" and self.gid in c.bank
        if c.mode == "record" and self.gid in c.layers:
            c.bank[self.gid] = (k[:, :, n_txt:].clone(), v[:, :, n_txt:].clone())
        if shared:   # target copy: [target text keys, source image keys], w-scaled positions
            kr, vr = c.bank[self.gid]
            qs, ks = apply_rope(q, k, c.pe_cross)
            _, krs = apply_rope(kr, kr, c.pe_cross[:, :, n_txt:])
            keys = torch.cat([ks[:, :, :n_txt], krs.to(ks.dtype).expand(B, -1, -1, -1)], dim=2)
            vals = torch.cat([v[:, :, :n_txt], vr.to(v.dtype).expand(B, -1, -1, -1)], dim=2)
            out = F.scaled_dot_product_attention(qs, keys, vals, dropout_p=0.0, is_causal=False)
            q_used, k_used = qs, ks
        elif c.mode == "record" and self.gid in c.layers and c.pe_cross is not None:
            # symmetric: the source copy attends to its own K / V with the same w-scaled positions
            # (ROCm SDPA needs equal k / v strides, hence contiguous)
            qs, ks = apply_rope(q, k, c.pe_cross)
            out = F.scaled_dot_product_attention(qs.contiguous(), ks.contiguous(), v.contiguous(), dropout_p=0.0,
                                                 is_causal=False)
            q_used, k_used = qs, ks
        else:
            if image_rotary_emb is not None:
                q, k = apply_rope(q, k, image_rotary_emb)
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            q_used, k_used = q, k
        out = out.transpose(1, 2).reshape(B, -1, attn.heads * hd).to(q.dtype)
        if c.cap is not None:
            _capture(c, self.gid, q_used, k_used, n_txt)
        if c.mode == "record":
            c.out_ref[self.gid] = out.detach()
        elif c.mode == "share" and self.gid in c.out_ref:
            r = c.out_ref[self.gid].float()
            o = out.float()
            cs = lambda a, b: (a * b).sum() / (a.norm() * b.norm() + 1e-8)
            c.sims.append(cs(r[:, n_txt:], o[:, n_txt:]) / (cs(r[:, :n_txt], o[:, :n_txt]) + 1e-8))
        if self.double:
            enc, img = out[:, :n_txt], out[:, n_txt:]
            return attn.to_out[1](attn.to_out[0](img)), attn.to_add_out(enc)
        return out


def collect(ctrl):
    """Per-block averaged maps accumulated since ctrl.cap["acc"] was last reset: {(branch, block group): map},
    float16, on the CPU."""
    return {key: (a[0] / a[1]).half().cpu() for key, a in ctrl.cap["acc"].items()}


def install(transformer):
    """Replace all FLUX attention processors by CoupledProcessors that share one controller (idempotent: the
    controller is stored on the transformer itself)."""
    ctrl = getattr(transformer, "_ultraedit_ctrl", None)
    if ctrl is not None:
        return ctrl
    ctrl = _Ctrl()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(CoupledProcessor(ctrl, i, True))
    for j, blk in enumerate(transformer.single_transformer_blocks):
        blk.attn.set_processor(CoupledProcessor(ctrl, N_DOUBLE + j, False))

    def pre_hook(module, args, kwargs):
        ctrl.mode = ctrl.queue.pop(0) if ctrl.queue else "off"
        ctrl.nfe += 1
    transformer.register_forward_pre_hook(pre_hook, with_kwargs=True)
    transformer._ultraedit_ctrl = ctrl
    return ctrl


class CoupledAttention:
    """Coupled K,V attention for one trajectory (source as the reference, symmetric positions, adaptive w).
    wrap(v_pair) returns a v_pair with the same signature; self.w (adaptive position weight) and self.cap_log
    (captured per-step attention maps) are trajectory state."""

    def __init__(self, ft, layers=SHARED_BLOCKS, thr=(0.9, 1.0)):
        self.info = ft
        self.ctrl = install(ft["transformer"])
        self.ctrl.L_txt = ft["L_txt"]
        self.ctrl.layers = set(layers)
        self.layers, self.thr = set(layers), thr
        img_ids = ft["img_ids"]
        if img_ids.dim() == 2:
            img_ids = img_ids[None]
        txt_ids = torch.zeros(img_ids.shape[0], ft["L_txt"], 3, device=img_ids.device, dtype=img_ids.dtype)
        self.ids = torch.cat([txt_ids, img_ids], dim=1)
        self.log = []       # per step (t, m, w)
        self.cap_log = []   # per step (sigma, {(branch, block group): map}) while ctrl.cap is on
        self.w = 1.0

    def wrap(self, v_pair):
        ctrl, info = self.ctrl, self.info
        modes = ["record", "share"]   # call order (source, target)

        def vp(z_a, z_b, sigma):
            ctrl.layers = self.layers
            w_now = self.w
            ctrl.pe_cross = info["transformer"].pos_embed(self.ids * w_now)
            ctrl.bank, ctrl.out_ref, ctrl.sims = {}, {}, []
            ctrl.queue = list(modes)
            if ctrl.cap is not None:
                ctrl.cap["acc"] = {}
            out = v_pair(z_a, z_b, sigma)
            ctrl.queue = []
            if ctrl.cap is not None:
                entry = (float(sigma), collect(ctrl))
                # an event that recomputes the step (coupling.sample) keeps only the last capture of the step
                if self.cap_log and self.cap_log[-1][0] == entry[0]:
                    self.cap_log[-1] = entry
                else:
                    self.cap_log.append(entry)
            m = float(torch.stack(ctrl.sims).mean()) if ctrl.sims else float("nan")
            if ctrl.sims:
                lo, hi = self.thr
                self.w = 0.0 if m > hi else 1.0 if m < lo else (hi - m) / (hi - lo)
            self.log.append(dict(t=round(float(sigma), 4), m=round(m, 4), w=round(w_now, 3)))
            ctrl.bank, ctrl.out_ref, ctrl.sims = {}, {}, []
            return out
        vp.ft = info
        return vp
