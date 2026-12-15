"""Stable Diffusion 3 Medium backbone: VAE encode / decode and the velocity pair v_pair(z_src, z_tar, sigma).

Differences from the FLUX backbone (only the model calls differ; the editor is the same):
  * guidance: SD3 uses classifier-free guidance. Each branch is one transformer call on two rows
    [unconditional (empty negative prompt), conditional], V = V_u + g (V_c - V_u); both branches use the same g, so a
    zero edit gives identical branches. Network calls are counted in transformer rows (4 per step).
  * no packing: the transformer takes (B, 16, H, W) latents and patchifies 2 x 2, the same (H/2, W/2) token grid as FLUX.
  * grid: s = linspace(1, 1/T, T) warped by SD3's fixed shift 3: sigma = shift s / (1 + (shift - 1) s), then 0.
    (The default SD3 scheduler grid ends with an almost empty step at sigma 0.009, which would move the editor's last
    step, the one that weights the source details by 1 - M, onto the second-to-last step.)
  * probe calls (call_src / call_tar) run the conditional row only: a probe is read for its attention maps.
Timestep convention: tensor(sigma * 1000.0); the source call precedes the target call (attention.py takes the modes in
call order).
"""
import contextlib

import numpy as np
import torch
from PIL import Image

MODEL_ID = "stabilityai/stable-diffusion-3-medium-diffusers"
CLIP_LEN = 77   # SD3 text sequence = [CLIP-L/G 77 | T5 256]


def sd3_sigmas(num_steps, shift):
    """Descending grid of num_steps + 1 noise levels ending with 0, warped by SD3's shift."""
    s = np.linspace(1.0, 1.0 / num_steps, num_steps)
    return [float(x) for x in shift * s / (1.0 + (shift - 1.0) * s)] + [0.0]


class SD3:
    """SD3 Medium pipeline in float16 (shift from the scheduler configuration, 3.0)."""

    def __init__(self, model_id=MODEL_ID, device="cuda", dtype=torch.float16):
        from diffusers import StableDiffusion3Pipeline
        self.device = torch.device(device)
        self.dtype = dtype
        self.pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=dtype).to(self.device)
        self.shift = float(self.pipe.scheduler.config.shift)

    def _autocast(self):
        if self.device.type == "cuda":   # also on ROCm
            return torch.autocast("cuda")
        return contextlib.nullcontext()

    def encode_image(self, image):
        """Path or PIL image -> source latent X_src (1, 16, H/8, W/8) float32; the image is cropped to a multiple of 16."""
        image = (image if isinstance(image, Image.Image) else Image.open(image)).convert("RGB")
        image = image.crop((0, 0, image.width - image.width % 16, image.height - image.height % 16))
        img = self.pipe.image_processor.preprocess(image).to(self.device, self.dtype)
        with self._autocast():
            lat = self.pipe.vae.encode(img).latent_dist.mode()
        cfg = self.pipe.vae.config
        return ((lat - cfg.shift_factor) * cfg.scaling_factor).float()

    def decode(self, lat):
        cfg = self.pipe.vae.config
        lat = (lat.to(self.device).float() / cfg.scaling_factor + cfg.shift_factor).to(self.dtype)
        with self._autocast():
            img = self.pipe.vae.decode(lat, return_dict=False)[0]
        return self.pipe.image_processor.postprocess(img)[0]

    def _embeds(self, prompt):
        pe, npe, pp, npp = self.pipe.encode_prompt(prompt=prompt, prompt_2=None, prompt_3=None, negative_prompt="",
                                                   do_classifier_free_guidance=True, device=self.device)
        return torch.cat([npe, pe]), torch.cat([npp, pp])   # rows [unconditional, conditional]

    def prepare(self, src_prompt, tar_prompt, x_src, num_steps, src_cfg, tar_cfg):
        """Velocity pair and grid. v_pair(z_a, z_b, sigma) -> (V(z_a; source prompt, src_cfg), V(z_b; target prompt,
        tar_cfg)), one two-row call each, source first. v_pair.ft carries what the region and attention code need."""
        pipe, dev = self.pipe, self.device
        se, sp = self._embeds(src_prompt)
        te, tp = self._embeds(tar_prompt)
        sigmas = sd3_sigmas(num_steps, self.shift)

        def call(z, emb, pool, g, sigma, cond_only=False):
            t = torch.tensor(sigma * 1000.0, device=dev)
            if cond_only:
                inp, emb, pool = z.to(self.dtype), emb[1:], pool[1:]
            else:
                inp = torch.cat([z, z]).to(self.dtype)
            out = pipe.transformer(hidden_states=inp, timestep=t.expand(inp.shape[0]), encoder_hidden_states=emb,
                                   pooled_projections=pool, joint_attention_kwargs=None, return_dict=False)[0]
            if cond_only:
                return out.float()
            u, c = out.chunk(2)
            return (u + g * (c - u)).float()

        def v_pair(z_a, z_b, sigma):
            return call(z_a, se, sp, src_cfg, sigma), call(z_b, te, tp, tar_cfg, sigma)

        H, W = x_src.shape[-2:]
        v_pair.ft = dict(transformer=pipe.transformer,
                         call_src=lambda z, sigma: call(z, se, sp, None, sigma, cond_only=True),
                         call_tar=lambda z, sigma: call(z, te, tp, None, sigma, cond_only=True),
                         tokenizer=pipe.tokenizer_3,   # T5-XXL, the same tokenizer as FLUX's tokenizer_2
                         t5_offset=CLIP_LEN, grid=(H // 2, W // 2))
        return v_pair, sigmas
