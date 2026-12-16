"""Coupled (shared) keys and values on SD3 Medium's joint blocks, and attention-map capture for the region mu.

SD3 Medium has 24 joint blocks (diffusers JointAttnProcessor2_0):
  * the joint sequence is [image N, text 333] with text = [CLIP-L/G 77 | T5 256];
  * there are no rotary positions (positions are sinusoidal embeddings added at the input), so the FLUX editor's
    positional weight has no counterpart: in a shared block the target query attends to [source image keys, target
    text keys], and the source branch attends to its own keys, so the two branches are symmetric;
  * each guided call has two rows [unconditional, conditional]; the target uses the source rows row by row, so a zero
    edit gives identical branches.

Each step makes two transformer calls (source, then target; a forward pre-hook takes the mode from ctrl.queue):
  * source ("record"): in the shared blocks (joint blocks 0-2) it stores its image keys / values and runs attention on
    contiguous tensors, the same SDPA call as the target branch;
  * target ("share"): in the shared blocks the image keys / values are the source's;
  * every other block, or mode "off": identical to JointAttnProcessor2_0.
Capture (ctrl.cap, for the attention region): image -> selected T5 tokens, softmax over the valid T5 tokens, from the
last row of the batch (the conditional row; probe calls have only that row), averaged over heads and over all 24 blocks.
Keys and values are made contiguous before SDPA where they are concatenated or stored (ROCm's SDPA can be silently
wrong when k and v have different strides). ctrl.nfe counts transformer rows (a guided call counts 2).
"""
import math

import torch
import torch.nn.functional as F

NUM_BLOCKS = 24
SHARED_BLOCKS = frozenset(range(3))   # joint blocks whose image keys / values the target takes from the source


class Controller:
    def __init__(self):
        self.mode = "off"         # off | record (source) | share (target) | probe_src | probe_tar
        self.queue = []           # modes of the next transformer calls (popped by the forward pre-hook)
        self.layers = frozenset()
        self.bank = {}            # block -> source (K_img, V_img), (B, heads, N, d)
        self.t5_off = 77          # start of the T5 segment in the text sequence
        self.cap = None           # capture spec: dict(tok={branch: T5 token positions}, n_valid=..., acc={})
        self.nfe = 0              # transformer rows


_BRANCH = {"record": "src", "share": "tar", "probe_src": "src", "probe_tar": "tar"}


def _capture(c, q, k, n_img):
    """Add this block's image -> selected-T5-token map (last row) to c.cap["acc"][branch]."""
    cap = c.cap
    br = _BRANCH.get(c.mode)
    if br is None or br not in cap["tok"]:
        return
    idx, nv = cap["tok"][br].to(q.device), int(cap["n_valid"][br])
    lo = n_img + c.t5_off
    qi, kt = q[-1:, :, :n_img].float(), k[-1:, :, lo:lo + nv].float()
    p = (qi @ kt.transpose(-1, -2) / math.sqrt(qi.shape[-1])).softmax(-1)[..., idx].mean(1)[0]     # (N_img, n_idx)
    acc = cap["acc"].setdefault(br, [0.0, 0])
    acc[0], acc[1] = acc[0] + p, acc[1] + 1


class JointShareProcessor:
    """Replaces JointAttnProcessor2_0 (diffusers 0.30.1); identical to it outside the shared blocks."""

    def __init__(self, ctrl, block):
        self.ctrl, self.block = ctrl, block

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, *args, **kwargs):
        c = self.ctrl
        assert hidden_states.ndim == 3 and encoder_hidden_states.ndim == 3
        assert attn.norm_q is None and attn.norm_k is None, "q / k normalization is not supported (SD3.5)"
        B, N = hidden_states.shape[0], hidden_states.shape[1]
        query = torch.cat([attn.to_q(hidden_states), attn.add_q_proj(encoder_hidden_states)], dim=1)
        key = torch.cat([attn.to_k(hidden_states), attn.add_k_proj(encoder_hidden_states)], dim=1)
        value = torch.cat([attn.to_v(hidden_states), attn.add_v_proj(encoder_hidden_states)], dim=1)
        hd = key.shape[-1] // attn.heads
        query = query.view(B, -1, attn.heads, hd).transpose(1, 2)
        key = key.view(B, -1, attn.heads, hd).transpose(1, 2)
        value = value.view(B, -1, attn.heads, hd).transpose(1, 2)
        if c.mode == "record" and self.block in c.layers:      # source: store, attend to itself
            c.bank[self.block] = (key[:, :, :N].clone(), value[:, :, :N].clone())
            out = F.scaled_dot_product_attention(query.contiguous(), key.contiguous(), value.contiguous(),
                                                 dropout_p=0.0, is_causal=False)
        elif c.mode == "share" and self.block in c.bank:       # target: [source image keys, own text keys]
            kr, vr = c.bank[self.block]
            assert kr.shape[0] == B, "source and target calls have different numbers of rows"
            keys = torch.cat([kr.to(key.dtype), key[:, :, N:]], dim=2)
            vals = torch.cat([vr.to(value.dtype), value[:, :, N:]], dim=2)
            out = F.scaled_dot_product_attention(query.contiguous(), keys, vals, dropout_p=0.0, is_causal=False)
        else:                                                  # = JointAttnProcessor2_0
            out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, -1, attn.heads * hd).to(query.dtype)
        if c.cap is not None:
            _capture(c, query, key, N)
        img, enc = out[:, :N], out[:, N:]
        img = attn.to_out[1](attn.to_out[0](img))
        if not attn.context_pre_only:
            enc = attn.to_add_out(enc)
        return img, enc


def collect(ctrl):
    """Block-averaged maps captured since ctrl.cap["acc"] was cleared: {branch: (N_img, n_tokens) map}, float16, CPU."""
    return {br: (a[0] / a[1]).half().cpu() for br, a in ctrl.cap["acc"].items()}


def install(transformer):
    """Replace the 24 joint attention processors by JointShareProcessor sharing one controller (idempotent: the
    controller is stored on the transformer itself)."""
    ctrl = getattr(transformer, "_ultraedit_ctrl", None)
    if ctrl is not None:
        return ctrl
    ctrl = Controller()
    assert len(transformer.transformer_blocks) == NUM_BLOCKS
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.attn.set_processor(JointShareProcessor(ctrl, i))

    def pre_hook(module, args, kwargs):
        ctrl.mode = ctrl.queue.pop(0) if ctrl.queue else "off"
        hs = kwargs.get("hidden_states", args[0] if args else None)
        ctrl.nfe += int(hs.shape[0]) if hs is not None else 1
    transformer.register_forward_pre_hook(pre_hook, with_kwargs=True)
    transformer._ultraedit_ctrl = ctrl
    return ctrl


class CoupledAttention:
    """Shared keys / values for one trajectory. wrap(v_pair) returns a v_pair with the same signature; while
    ctrl.cap is set, self.cap_log holds the maps of every step as (sigma, collect(ctrl))."""

    def __init__(self, ft, layers=SHARED_BLOCKS):
        self.ctrl = install(ft["transformer"])
        self.ctrl.t5_off = ft["t5_offset"]
        self.layers = frozenset(layers)
        self.ctrl.layers = self.layers
        self.cap_log = []

    def wrap(self, v_pair):
        ctrl = self.ctrl

        def vp(z_a, z_b, sigma):
            ctrl.layers = self.layers
            ctrl.bank = {}
            ctrl.queue = ["record", "share"]   # call order (source, target)
            if ctrl.cap is not None:
                ctrl.cap["acc"] = {}
            out = v_pair(z_a, z_b, sigma)
            ctrl.queue = []
            if ctrl.cap is not None:
                entry = (float(sigma), collect(ctrl))
                # scaling back recomputes its step: keep only the last evaluation of a step
                if self.cap_log and self.cap_log[-1][0] == entry[0]:
                    self.cap_log[-1] = entry
                else:
                    self.cap_log.append(entry)
            ctrl.bank = {}
            return out
        vp.ft = v_pair.ft
        return vp
