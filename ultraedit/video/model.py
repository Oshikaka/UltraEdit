"""Wan2.1-T2V-1.3B wrapper for video editing: model loading, text embeddings, VAE encode / decode, the flow-matching
grid, guided velocities, and an attention processor that records image-to-text cross-attention for the edit region.

Conventions (same as the image editor):
    Z_t = (1 - t) X + t N,   v(z, t) ~ E[N - X | Z_t = z],   x0_hat = z - t v.
Latents are 5-D, (1, 16, F', H / 8, W / 8) with F' = (F - 1) / 4 + 1; masks are (1, 1, F', H / 8, W / 8).
"""
import html
import math

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
_VAE_CUDNN = torch.version.hip is None      # MIOpen off for the VAE on ROCm (slow conv3d search); cuDNN on with CUDA

# Wan2.1's official default negative prompt (`sample_neg_prompt` in the Wan2.1 repository's shared_config.py). It is part
# of the guidance input of every step, so it is kept verbatim (it lists quality defects: over-exposure, blur, subtitles,
# static frames, JPEG artifacts, malformed hands and faces, extra limbs, cluttered background, walking backwards, ...).
WAN_NEGATIVE_PROMPT = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，"
                       "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
                       "杂乱的背景，三条腿，背景人很多，倒着走")


class AttentionRecorder:
    """Shared state of the attention processors.

    branch:   which copy the current transformer call belongs to ("src", "tar" or None); set by `WanEditor.velocity`.
    capture:  None, or dict(tok={branch: LongTensor of text-token indices}, n_valid={branch: number of valid tokens},
              layers=None or a set of block indices). Only the conditional half of the guidance batch is recorded.
    acc / n:  {branch: (N_video_tokens, n_tok) summed attention probabilities} and the number of layers summed.
    """

    def __init__(self):
        self.branch = None
        self.capture = None
        self.acc = {}
        self.n = {}

    def reset(self):
        self.acc, self.n = {}, {}

    def mean(self, branch):
        """Layer-averaged attention map of one copy, or None if nothing was recorded."""
        a = self.acc.get(branch)
        return None if a is None else a / self.n[branch]


class WanAttnProcessor:
    """Wan attention with contiguous q / k / v before scaled_dot_product_attention (on ROCm, SDPA is silently wrong
    when k and v have different strides, which Wan's own processor produces after the rotary embedding), plus the
    image-to-text cross-attention recording used to build the edit region."""

    def __init__(self, rec, layer, cross):
        self.rec, self.layer, self.cross = rec, layer, cross

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None):
        assert attn.add_k_proj is None, "text-to-video model only (no image context)"
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        q = attn.to_q(hidden_states)
        k = attn.to_k(encoder_hidden_states)
        v = attn.to_v(encoder_hidden_states)
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        q = q.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        k = k.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        v = v.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        if rotary_emb is not None:
            def rope(x, freqs):
                xr = torch.view_as_complex(x.to(torch.float64).unflatten(3, (-1, 2)))
                return torch.view_as_real(xr * freqs).flatten(3, 4).type_as(x)
            q, k = rope(q, rotary_emb), rope(k, rotary_emb)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        rec = self.rec
        if self.cross and rec.capture is not None and rec.branch in rec.capture["tok"] and \
                (rec.capture.get("layers") is None or self.layer in rec.capture["layers"]):
            idx = rec.capture["tok"][rec.branch].to(q.device)
            nv = int(rec.capture["n_valid"][rec.branch])
            b = q.shape[0] - 1                                     # conditional half (batch = [uncond, cond])
            qi, kt = q[b].float(), k[b, :, :nv].float()           # (heads, N, d), (heads, nv, d)
            p = (qi @ kt.transpose(-1, -2) / math.sqrt(qi.shape[-1])).softmax(-1)[..., idx].mean(0)   # (N, n_idx)
            rec.acc[rec.branch] = rec.acc.get(rec.branch, 0) + p
            rec.n[rec.branch] = rec.n.get(rec.branch, 0) + 1
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3).type_as(q)
        out = attn.to_out[0](out)
        return attn.to_out[1](out)


def prompt_clean(text):
    """Prompt cleaning as in WanPipeline (ftfy, HTML unescape, collapse whitespace), so that the region's words are
    found in the same text the text encoder sees."""
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except ImportError:
        pass
    text = html.unescape(html.unescape(text))
    return " ".join(text.split()).strip()


class WanEditor:
    """Wan2.1-T2V-1.3B (transformer and text encoder in bfloat16, VAE in float32) with the recording processors."""

    def __init__(self, device="cuda", dtype=torch.bfloat16, model_id=MODEL_ID, shift=3.0):
        from diffusers import AutoencoderKLWan, WanPipeline
        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=dtype).to(device)
        self.device, self.dtype, self.shift = device, dtype, shift
        self.transformer = self.pipe.transformer
        self.vae = self.pipe.vae
        self.rec = AttentionRecorder()
        for li, blk in enumerate(self.transformer.blocks):
            blk.attn1.set_processor(WanAttnProcessor(self.rec, li, cross=False))
            blk.attn2.set_processor(WanAttnProcessor(self.rec, li, cross=True))
        zc = self.vae.config
        self.lat_mean = torch.tensor(zc.latents_mean).view(1, zc.z_dim, 1, 1, 1).to(device)
        self.lat_std = torch.tensor(zc.latents_std).view(1, zc.z_dim, 1, 1, 1).to(device)
        self.tokenizer = self.pipe.tokenizer
        self._emb = {}

    # -- text
    @torch.no_grad()
    def embed(self, prompt):
        """umT5 embedding (1, 512, 4096), zero-padded after the valid length as in WanPipeline; cached per prompt."""
        if prompt not in self._emb:
            pe, _ = self.pipe.encode_prompt(prompt=prompt, do_classifier_free_guidance=False, max_sequence_length=512,
                                            device=self.device)
            self._emb[prompt] = pe.to(self.dtype)
        return self._emb[prompt]

    def negative_embedding(self):
        return self.embed(WAN_NEGATIVE_PROMPT)

    # -- video <-> latent
    @torch.no_grad()
    def encode_video(self, frames):
        """frames: uint8 (F, H, W, 3) with F = 4k + 1. Returns the normalized posterior-mean latent (1, 16, F', H/8, W/8),
        float32. On ROCm, MIOpen is disabled for the VAE: its conv3d search is very slow, worst under deterministic
        mode (cuDNN stays on with CUDA)."""
        x = torch.from_numpy(np.ascontiguousarray(frames)).permute(3, 0, 1, 2)[None].float() / 127.5 - 1
        with torch.backends.cudnn.flags(enabled=_VAE_CUDNN):
            z = self.vae.encode(x.to(self.device, torch.float32)).latent_dist.mode()
        return ((z - self.lat_mean) / self.lat_std).float()

    @torch.no_grad()
    def decode(self, z):
        """Normalized latent -> uint8 frames (F, H, W, 3)."""
        with torch.backends.cudnn.flags(enabled=_VAE_CUDNN):
            x = self.vae.decode((z.float() * self.lat_std + self.lat_mean).to(torch.float32), return_dict=False)[0]
        x = ((x[0].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)       # (3, F, H, W)
        return x.permute(1, 2, 3, 0).cpu().numpy()

    # -- schedule
    def sigmas(self, steps, shift=None):
        """Flow-matching grid: linspace(1, 1/steps, steps) through Wan's resolution shift (3.0 at 480p), then 0."""
        sh = self.shift if shift is None else float(shift)
        s = np.linspace(1.0, 1.0 / steps, steps)
        s = sh * s / (1 + (sh - 1) * s)
        return [float(v) for v in s] + [0.0]

    # -- velocity
    @torch.no_grad()
    def velocity(self, z, sigma, emb, cfg, branch=None):
        """Guided velocity v_u + cfg (v_c - v_u) with batch [negative prompt, prompt]; `branch` only tags the
        attention recording."""
        self.rec.branch = branch
        zz = torch.cat([z, z]).to(self.dtype)
        ee = torch.cat([self.negative_embedding(), emb])
        t = torch.full((2,), sigma * 1000.0, device=self.device)
        out = self.transformer(hidden_states=zz, timestep=t, encoder_hidden_states=ee, return_dict=False)[0].float()
        self.rec.branch = None
        return out[:1] + cfg * (out[1:] - out[:1])

    def velocity_pair(self, src_prompt, tar_prompt, src_cfg, tar_cfg):
        """Returns v_pair(z_src, z_tar, t) -> (v_src, v_tar), the source copy evaluated first."""
        es, et = self.embed(src_prompt), self.embed(tar_prompt)

        def v_pair(z_src, z_tar, sigma):
            return self.velocity(z_src, sigma, es, src_cfg, "src"), self.velocity(z_tar, sigma, et, tar_cfg, "tar")
        return v_pair

    # -- plain generation (how the Wan-generated example clips were made)
    @torch.no_grad()
    def generate(self, prompt, num_frames=41, height=480, width=832, steps=40, cfg=5.0, seed=0):
        """Text-to-video with the Euler step on the same grid (guidance `cfg`, Wan's negative prompt). Returns the
        latent; `decode` it to frames."""
        f_lat = (num_frames - 1) // 4 + 1
        g = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn((1, 16, f_lat, height // 8, width // 8), generator=g, device=self.device)
        sig = self.sigmas(steps)
        e = self.embed(prompt)
        for t, tn in zip(sig[:-1], sig[1:]):
            z = z + (tn - t) * self.velocity(z, t, e, cfg)
        return z


def load_editor(model_id=MODEL_ID, *, device="cuda", deterministic=True):
    """Load Wan2.1-T2V-1.3B with the recording attention processors. deterministic: torch.use_deterministic_algorithms
    (repeatable results on the same hardware and software)."""
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return WanEditor(device=device, model_id=model_id)
