"""FLUX.1-dev backbone: VAE encoding / decoding and the velocity pair of the two copies.

Conventions: Z_t = (1 - t) X + t N, v ~ E[N - X | Z_t], x0 = z - t v. Outside model calls, latents are unpacked
(B, 16, H, W) float32; the model weights are float16.

Numerical notes (do not change): the timestep is built as tensor(sigma * 1000.0) and divided by 1000 in the call;
the two copies are always evaluated source first, then target (the attention processors in attention.py take their
modes in call order: the source copy records K / V, the target copy reads them).
"""
import contextlib

import numpy as np
import torch
from PIL import Image

MODEL_ID = "black-forest-labs/FLUX.1-dev"


def calculate_shift(image_seq_len, base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.16):
    """Resolution shift mu of the FLUX schedule."""
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


def transformer_call(pipe, latents, prompt_embeds, pooled_prompt_embeds, guidance, text_ids, latent_image_ids, t):
    """One transformer call (1 NFE) on packed latents."""
    timestep = t.expand(latents.shape[0])
    with torch.no_grad():
        noise_pred = pipe.transformer(
            hidden_states=latents,
            timestep=timestep / 1000,
            guidance=guidance,
            encoder_hidden_states=prompt_embeds,
            txt_ids=text_ids,
            img_ids=latent_image_ids,
            pooled_projections=pooled_prompt_embeds,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]
    return noise_pred


class Flux:
    """FLUX.1-dev pipeline in float16."""

    def __init__(self, model_id=MODEL_ID, device="cuda", dtype=torch.float16):
        from diffusers import FluxPipeline
        self.device = torch.device(device)
        self.dtype = dtype
        self.pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=dtype).to(self.device)

    def _autocast(self):
        if self.device.type == "cuda":  # also "cuda" on ROCm
            return torch.autocast("cuda")
        return contextlib.nullcontext()

    @torch.no_grad()
    def encode_image(self, image):
        """Path or PIL image -> source latent X_src (1, 16, H/8, W/8) float32. The image is first cropped to a
        multiple of 16 pixels."""
        image = (image if isinstance(image, Image.Image) else Image.open(image)).convert("RGB")
        image = image.crop((0, 0, image.width - image.width % 16, image.height - image.height % 16))
        img = self.pipe.image_processor.preprocess(image).to(self.device, self.dtype)
        with self._autocast():
            lat = self.pipe.vae.encode(img).latent_dist.mode()
        cfg = self.pipe.vae.config
        return ((lat - cfg.shift_factor) * cfg.scaling_factor).float()

    @torch.no_grad()
    def decode(self, lat):
        """Latent (1, 16, H, W) -> PIL image."""
        cfg = self.pipe.vae.config
        lat = (lat.to(self.device).float() / cfg.scaling_factor + cfg.shift_factor).to(self.dtype)
        with self._autocast():
            img = self.pipe.vae.decode(lat, return_dict=False)[0]
        return self.pipe.image_processor.postprocess(img)[0]

    def prepare(self, src_prompt, tar_prompt, x_src, num_steps, src_guidance, tar_guidance):
        """Velocity pair of the two prompts and the sigma grid (descending, ending at 0, length num_steps + 1).

        v_pair(z_a, z_b, sigma) -> (V(z_a; source prompt), V(z_b; target prompt)), 1 NFE each, source first.
        v_pair.ft holds the transformer, single calls call_src / call_tar (attention probes), the text length L_txt,
        the T5 tokenizer, the image token ids and the token grid."""
        from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps
        pipe, dev = self.pipe, self.device
        B, _, H, W = x_src.shape
        C = pipe.transformer.config.in_channels // 4
        oh, ow = H * pipe.vae_scale_factor // 2, W * pipe.vae_scale_factor // 2
        _, img_ids = pipe.prepare_latents(batch_size=B, num_channels_latents=C, height=oh, width=ow,
                                          dtype=self.dtype, device=dev, generator=None,
                                          latents=x_src.to(self.dtype))
        se, sp, sids = pipe.encode_prompt(prompt=src_prompt, prompt_2=None, device=dev)
        te, tp, tids = pipe.encode_prompt(prompt=tar_prompt, prompt_2=None, device=dev)

        sched = pipe.scheduler
        mu = calculate_shift((H // 2) * (W // 2), sched.config.base_image_seq_len, sched.config.max_image_seq_len,
                             sched.config.base_shift, sched.config.max_shift)
        retrieve_timesteps(sched, num_steps, dev, timesteps=None, sigmas=np.linspace(1.0, 1 / num_steps, num_steps),
                           mu=mu)
        sigmas = sched.sigmas.tolist()

        if pipe.transformer.config.guidance_embeds:   # FLUX.1-dev's distilled guidance embedding
            sg_at = lambda sigma: torch.tensor([src_guidance], device=dev).expand(B)
            tg_at = lambda sigma: torch.tensor([tar_guidance], device=dev).expand(B)
        else:
            sg_at = lambda sigma: None
            tg_at = lambda sigma: None
        pack = lambda z: pipe._pack_latents(z.to(self.dtype), B, C, H, W)
        unpack = lambda p: pipe._unpack_latents(p, oh, ow, pipe.vae_scale_factor)

        def v_pair(z_a, z_b, sigma):
            t = torch.tensor(sigma * 1000.0, device=dev)
            v_a = transformer_call(pipe, latents=pack(z_a), prompt_embeds=se, pooled_prompt_embeds=sp,
                                   guidance=sg_at(sigma), text_ids=sids, latent_image_ids=img_ids, t=t)
            v_b = transformer_call(pipe, latents=pack(z_b), prompt_embeds=te, pooled_prompt_embeds=tp,
                                   guidance=tg_at(sigma), text_ids=tids, latent_image_ids=img_ids, t=t)
            return unpack(v_a).float(), unpack(v_b).float()

        def call_src(z, sigma):
            """Single call with the source prompt (attention probe)."""
            t = torch.tensor(sigma * 1000.0, device=dev)
            return unpack(transformer_call(pipe, latents=pack(z), prompt_embeds=se, pooled_prompt_embeds=sp,
                                           guidance=sg_at(sigma), text_ids=sids, latent_image_ids=img_ids,
                                           t=t)).float()

        def call_tar(z, sigma):
            """Single call with the target prompt (attention probe)."""
            t = torch.tensor(sigma * 1000.0, device=dev)
            return unpack(transformer_call(pipe, latents=pack(z), prompt_embeds=te, pooled_prompt_embeds=tp,
                                           guidance=tg_at(sigma), text_ids=tids, latent_image_ids=img_ids,
                                           t=t)).float()

        v_pair.ft = dict(transformer=pipe.transformer, call_src=call_src, call_tar=call_tar, L_txt=se.shape[1],
                         tokenizer=pipe.tokenizer_2, img_ids=img_ids, grid=(H // 2, W // 2), mu=float(mu))
        return v_pair, sigmas
