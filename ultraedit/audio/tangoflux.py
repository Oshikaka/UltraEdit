"""TangoFlux backbone (declare-lab/TangoFlux, a 515M FLUX-style MMDiT trained with rectified flow).

Conventions (the same as the image editor):

    Z_t = (1 - t) X + t N,   v(z, t) ~ E[N - X | Z_t = z],   x0_hat = z - t v.

TangoFlux uses exactly this convention (flow-matching Euler scheduler, shift 1, grid linspace(1, 1/T, T) + 0).
Latents come from the Stable Audio Open Oobleck VAE (44.1 kHz stereo, hop 2048, i.e. 21.5 frames per second,
64 channels). TangoFlux pads every clip to 30 s before encoding (645 frames) and passes the true duration as an extra
text token and as a global condition; the source is handled the same way. Latents are (1, N, 64) with N = 645, and
masks are (1, N, 1): the region lives on the time axis only (one token per frame).

The network is re-implemented here (weights from tangoflux.safetensors) so that its attention processors can be
replaced. The processors read the attention of audio frames to selected text tokens in the single-stream blocks,
which gives the edit region. The coupled K,V attention of the image editor is not used for sound.

ROCm note: scaled_dot_product_attention is silently wrong on some ROCm builds when k and v have different strides,
which the single-stream blocks trigger (k is a new tensor after the rotary embedding, v a transposed view). The
processor makes q, k and v contiguous (harmless on CUDA).
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_ID = "declare-lab/TangoFlux"
T5_ID = "google/flan-t5-large"
SR = 44100
HOP = 2048                      # total downsampling of the Oobleck VAE (2 * 4 * 4 * 8 * 8)
MAX_DUR = 30.0
FPS = SR / HOP                  # 21.53 latent frames per second


def frames_of(sec):
    return int(math.ceil(sec * FPS))


# ----------------------------------------------------------------------------------------------------------------
# attention processor: contiguous q / k / v + audio -> text attention capture

class AttentionCapture:
    """State shared by the attention processors.

    branch: the copy the current call belongs to ("src", "tar" or None); n_txt: number of text tokens of the call
    (T5 tokens + the duration token); tokens: None or dict(tok={branch: LongTensor of T5 positions},
    n_valid={branch: number of valid T5 tokens incl. </s>}); acc: {branch: [sum of maps, number of layers]}, recorded
    on the conditional half of the guided batch in the single-stream blocks.
    """

    def __init__(self):
        self.branch = None
        self.n_txt = None
        self.tokens = None
        self.acc = {}

    def collect(self):
        """acc -> {branch: (N, n_tokens) mean map over layers and calls (CPU float32)}; resets acc."""
        out = {k: (a[0] / a[1]).float().cpu() for k, a in self.acc.items()}
        self.acc = {}
        return out


class TangoFluxAttnProcessor:
    def __init__(self, capture, double):
        self.capture, self.double = capture, double

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        from diffusers.models.embeddings import apply_rotary_emb
        c = self.capture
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
            n_txt = c.n_txt
        if image_rotary_emb is not None:
            q, k = apply_rotary_emb(q, image_rotary_emb), apply_rotary_emb(k, image_rotary_emb)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()      # ROCm SDPA stride bug
        if not self.double and c.tokens is not None and c.branch in c.tokens["tok"]:
            idx = c.tokens["tok"][c.branch].to(q.device)
            nv = int(c.tokens["n_valid"][c.branch])
            # conditional half of the batch; softmax over the valid T5 tokens only
            qi, kt = q[-1, :, n_txt:].float(), k[-1, :, :nv].float()
            p = (qi @ kt.transpose(-1, -2) / math.sqrt(qi.shape[-1])).softmax(-1)[..., idx].mean(0)   # (N_audio, n_idx)
            a = c.acc.setdefault(c.branch, [0.0, 0])
            a[0], a[1] = a[0] + p, a[1] + 1
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(B, -1, attn.heads * hd).to(q.dtype)
        if self.double:
            enc, img = out[:, :n_txt], out[:, n_txt:]
            return attn.to_out[1](attn.to_out[0](img)), attn.to_add_out(enc)
        return out


# ----------------------------------------------------------------------------------------------------------------
# TangoFlux network (re-implemented from declare-lab/TangoFlux model.py; weights from tangoflux.safetensors)

class _PosEmb(nn.Module):
    """Continuous-time Fourier features (StableAudioPositionalEmbedding)."""

    def __init__(self, dim):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(dim // 2))

    def forward(self, times):
        times = times[..., None]
        freqs = times * self.weights[None] * 2 * math.pi
        return torch.cat((times, freqs.sin(), freqs.cos()), dim=-1)


class _DurationEmbedder(nn.Module):
    def __init__(self, dim, min_value, max_value, internal_dim=256):
        super().__init__()
        self.time_positional_embedding = nn.Sequential(_PosEmb(internal_dim), nn.Linear(internal_dim + 1, dim))
        self.dim, self.min_value, self.max_value = dim, min_value, max_value

    def forward(self, floats):
        floats = floats.clamp(self.min_value, self.max_value)
        x = (floats - self.min_value) / (self.max_value - self.min_value)
        x = x.to(next(self.time_positional_embedding.parameters()).dtype)
        return self.time_positional_embedding(x).view(-1, 1, self.dim)


class _TangoFluxNet(nn.Module):
    def __init__(self, cfg, t5_config):
        super().__init__()
        from diffusers import FluxTransformer2DModel
        from transformers import T5EncoderModel
        self.text_encoder = T5EncoderModel(t5_config)
        d = t5_config.d_model
        self.fc = nn.Sequential(nn.Linear(d, cfg["joint_attention_dim"]), nn.ReLU())
        self.duration_emebdder = _DurationEmbedder(d, min_value=0, max_value=cfg["max_duration"])   # checkpoint key
        self.transformer = FluxTransformer2DModel(
            in_channels=cfg["in_channels"], num_layers=cfg["num_layers"], num_single_layers=cfg["num_single_layers"],
            attention_head_dim=cfg["attention_head_dim"], num_attention_heads=cfg["num_attention_heads"],
            joint_attention_dim=cfg["joint_attention_dim"], pooled_projection_dim=d, guidance_embeds=False)


class TangoFluxEditor:
    """TangoFlux wrapper. model_id: Hugging Face repository of TangoFlux; dtype: compute precision of the transformer
    and the text encoder (weights are float32); the VAE always runs in float32, with MIOpen disabled on ROCm (cuDNN stays enabled on CUDA)."""

    def __init__(self, model_id=MODEL_ID, device="cuda", dtype=torch.float32):
        from diffusers import AutoencoderOobleck
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import T5Config, T5TokenizerFast
        root = snapshot_download(model_id)
        with open(os.path.join(root, "config.json")) as f:
            cfg = json.load(f)
        assert cfg["text_encoder_name"] == T5_ID
        t5c = T5Config.from_pretrained(T5_ID)
        self.tokenizer = T5TokenizerFast.from_pretrained(T5_ID)
        net = _TangoFluxNet(cfg, t5c)
        missing, unexpected = net.load_state_dict(load_file(os.path.join(root, "tangoflux.safetensors")), strict=False)
        # only the input embedding of the T5 encoder is missing: it is tied to shared.weight
        assert set(missing) <= {"text_encoder.encoder.embed_tokens.weight"} and not unexpected, (missing, unexpected)
        assert net.text_encoder.encoder.embed_tokens.weight.data_ptr() == net.text_encoder.shared.weight.data_ptr()
        self.net = net.to(device, dtype).eval()
        self.tr = self.net.transformer
        self.vae = AutoencoderOobleck()
        self.vae.load_state_dict(load_file(os.path.join(root, "vae.safetensors")))
        self.vae = self.vae.to(device, torch.float32).eval()
        assert self.vae.config.sampling_rate == SR and int(np.prod(self.vae.config.downsampling_ratios)) == HOP
        self.device, self.dtype, self.cfg = device, dtype, cfg
        self.N = cfg["audio_seq_len"]                   # 645
        self.capture = AttentionCapture()
        for blk in self.tr.transformer_blocks:
            blk.attn.set_processor(TangoFluxAttnProcessor(self.capture, True))
        for blk in self.tr.single_transformer_blocks:
            blk.attn.set_processor(TangoFluxAttnProcessor(self.capture, False))
        self._cond = {}

    # -- text / duration conditioning (the classifier-free guidance path of TangoFlux)
    @torch.no_grad()
    def cond(self, prompt, duration):
        """Conditioning of the guided batch [uncond(""), cond(prompt)]: ehs (2, L + 1, 1024) (T5 output + duration
        token), pooled (2, 1024), n_valid (number of valid T5 tokens of the prompt, incl. </s>). The empty prompt is
        padded to the same length without an attention mask, as in TangoFlux."""
        key = (prompt, round(float(duration), 4))
        if key in self._cond:
            return self._cond[key]
        tok, te, dev = self.tokenizer, self.net.text_encoder, self.device
        b = tok([prompt], max_length=tok.model_max_length, padding=True, truncation=True, return_tensors="pt")
        L = b.input_ids.shape[1]
        u = tok([""], max_length=L, padding="max_length", truncation=True, return_tensors="pt")
        ids = torch.cat([u.input_ids, b.input_ids]).to(dev)
        am = torch.cat([u.attention_mask, b.attention_mask]).to(dev)
        e = torch.cat([te(input_ids=ids[:1], attention_mask=am[:1])[0], te(input_ids=ids[1:], attention_mask=am[1:])[0]])
        m = (am == 1).unsqueeze(-1).expand_as(e)
        pooled = torch.nanmean(torch.where(m, e, torch.tensor(float("nan"), device=dev, dtype=e.dtype)), dim=1)
        pooled = self.net.fc(pooled)
        dur = self.net.duration_emebdder(torch.tensor([float(duration)], device=dev)).repeat(2, 1, 1)
        ehs = torch.cat([e, dur.to(e.dtype)], dim=1)
        c = dict(ehs=ehs, pooled=pooled, n_valid=int(b.attention_mask.sum()), L=L)
        self._cond[key] = c
        return c

    # -- audio <-> latent
    @torch.no_grad()
    def encode(self, wav):
        """wav: float32 numpy (2, n) at 44.1 kHz, at most 30 s. Padded with zeros to 30 s and encoded (posterior mode);
        returns (1, N, 64) float32."""
        n = int(MAX_DUR * SR)
        x = np.zeros((2, n), np.float32)
        x[:, :min(n, wav.shape[1])] = wav[:, :n]
        with torch.backends.cudnn.flags(enabled=torch.version.hip is None):     # MIOpen off on ROCm
            z = self.vae.encode(torch.from_numpy(x)[None].to(self.device)).latent_dist.mode()
        z = z.transpose(1, 2).float()
        assert z.shape[1] >= self.N, z.shape
        return z[:, :self.N].contiguous()

    @torch.no_grad()
    def decode(self, z, n_samples=None):
        """(1, N, 64) -> float32 numpy (2, n_samples) in [-1, 1]."""
        with torch.backends.cudnn.flags(enabled=torch.version.hip is None):     # MIOpen off on ROCm
            w = self.vae.decode(z.transpose(1, 2).float()).sample[0].float()
        w = w[:, :n_samples] if n_samples is not None else w
        return w.clamp(-1, 1).cpu().numpy()

    # -- schedule
    @staticmethod
    def sigmas(T):
        return [float(s) for s in np.linspace(1.0, 1.0 / T, T)] + [0.0]

    # -- velocity
    @torch.no_grad()
    def velocity(self, z, sigma, c, cfg, branch=None):
        """Guided velocity v = v_u + cfg (v_c - v_u) on the batch [uncond, cond]; branch only labels the attention
        capture."""
        self.capture.branch, self.capture.n_txt = branch, c["ehs"].shape[1]
        N = z.shape[1]
        zz = torch.cat([z, z]).to(self.dtype)
        txt_ids = torch.zeros(c["ehs"].shape[1], 3, device=self.device, dtype=self.dtype)
        img_ids = torch.arange(N, device=self.device, dtype=self.dtype)[:, None].repeat(1, 3)
        out = self.tr(hidden_states=zz, timestep=torch.full((2,), float(sigma), device=self.device, dtype=self.dtype),
                      guidance=None, pooled_projections=c["pooled"].to(self.dtype), encoder_hidden_states=c["ehs"].to(self.dtype),
                      txt_ids=txt_ids, img_ids=img_ids, return_dict=False)[0].float()
        self.capture.branch = None
        return out[:1] + cfg * (out[1:] - out[:1])

    def make_v_pair(self, src_prompt, tar_prompt, duration, src_cfg, tar_cfg):
        """v_pair(z_src, z_tar, t) -> (v_src, v_tar): the source copy with the source prompt, the target copy with the
        target prompt."""
        cs, ct = self.cond(src_prompt, duration), self.cond(tar_prompt, duration)

        def v_pair(z_src, z_tar, sigma):
            return self.velocity(z_src, sigma, cs, src_cfg, "src"), self.velocity(z_tar, sigma, ct, tar_cfg, "tar")
        v_pair.cs, v_pair.ct = cs, ct
        return v_pair

    # -- plain text-to-audio generation (Euler, as TangoFlux's inference_flow); used to make generated sources
    @torch.no_grad()
    def generate(self, prompt, duration=10.0, T=50, cfg=4.5, seed=0):
        g = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn((1, self.N, 64), generator=g, device=self.device)
        c = self.cond(prompt, duration)
        sig = self.sigmas(T)
        for t, tn in zip(sig[:-1], sig[1:]):
            z = z + (tn - t) * self.velocity(z, t, c, cfg)
        return z
