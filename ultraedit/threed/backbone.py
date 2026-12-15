"""TRELLIS-text backbone (microsoft/TRELLIS), loaded from an upstream clone without its compiled extensions.

TRELLIS's code is not vendored: clone it at the pinned commit and point ``TRELLIS_ROOT`` (or ``trellis_root=``) at it::

    git clone --recursive https://github.com/microsoft/TRELLIS.git
    git -C TRELLIS checkout 193e0502b5cb3eb5997ec457d5340e95d09b158e && git -C TRELLIS submodule update --init

Only ``trellis.models`` and ``trellis.modules`` are imported; ``trellis/__init__.py`` (which pulls in the pipelines,
rembg, open3d, nvdiffrast, ...) is bypassed. Backends:

* ``"torch"`` (default; the paper's setting): dense attention through PyTorch SDPA, and pure-PyTorch stand-ins for
  spconv (submanifold convolution), xformers (block-diagonal attention) and kaolin (``shims/``). Runs on ROCm and CUDA
  without any of TRELLIS's CUDA extensions.
* ``"native"``: TRELLIS's own backends (``ATTN_BACKEND`` / ``SPARSE_BACKEND`` / ``SPARSE_ATTN_BACKEND`` from the
  environment, TRELLIS's defaults otherwise), with spconv, flash-attn or xformers installed as in TRELLIS's
  ``setup.sh``. Faster on NVIDIA GPUs, but not bitwise equal to the ``"torch"`` backend.

Scaled dot-product attention is called with contiguous q, k, v: on some ROCm builds of PyTorch, SDPA is silently wrong
when k and v have different strides, which TRELLIS's ``qk_rms_norm`` path produces. The copy is harmless elsewhere.
"""
import contextlib
import io
import json
import os
import sys
import types

import torch
import torch.nn.functional as F

TRELLIS_URL = "https://github.com/microsoft/TRELLIS.git"
TRELLIS_COMMIT = "193e0502b5cb3eb5997ec457d5340e95d09b158e"
MODEL_ID = "microsoft/TRELLIS-text-xlarge"
DECODER_ID = "microsoft/TRELLIS-image-large"     # pipeline.json refers to it as JeffreyXiang/TRELLIS-image-large
SHIMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shims")

_TRELLIS = None


def _sdpa_contiguous(q, k, v, *a, **kw):
    return F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(), *a, **kw)


def import_trellis(trellis_root=None, backend="torch"):
    """Import ``trellis.models`` and ``trellis.modules.sparse`` from a TRELLIS clone (once per process)."""
    global _TRELLIS
    if _TRELLIS is not None:
        if _TRELLIS.backend != backend:
            raise RuntimeError(f"TRELLIS is already imported with backend {_TRELLIS.backend!r}")
        return _TRELLIS
    root = trellis_root or os.environ.get("TRELLIS_ROOT")
    if not root or not os.path.isdir(os.path.join(root, "trellis", "modules")):
        raise RuntimeError(f"Set TRELLIS_ROOT (or pass trellis_root) to a clone of {TRELLIS_URL} at commit "
                           f"{TRELLIS_COMMIT}, cloned with --recursive (FlexiCubes submodule); got {root!r}")
    if backend == "torch":
        os.environ["ATTN_BACKEND"] = "sdpa"
        os.environ["SPARSE_BACKEND"] = "spconv"            # served by shims/spconv
        os.environ["SPARSE_ATTN_BACKEND"] = "xformers"     # served by shims/xformers
        os.environ.setdefault("SPCONV_ALGO", "native")
        for name in ("spconv", "xformers", "kaolin"):
            mod = sys.modules.get(name)
            if mod is not None and not os.path.abspath(getattr(mod, "__file__", "") or "").startswith(SHIMS):
                raise RuntimeError(f"{name} is already imported; backend='torch' needs its stand-in from {SHIMS}")
        if SHIMS not in sys.path:
            sys.path.insert(0, SHIMS)
    elif backend == "native":
        if SHIMS not in sys.path:
            sys.path.append(SHIMS)                         # stand-ins only for packages that are not installed
    else:
        raise ValueError(f"backend must be 'torch' or 'native', got {backend!r}")
    if "trellis" not in sys.modules:
        pkg = types.ModuleType("trellis")
        pkg.__path__ = [os.path.join(root, "trellis")]
        sys.modules["trellis"] = pkg
    # TRELLIS prints its backend names on import ("spconv", "xformers"); with backend="torch" these are the
    # stand-ins of shims/, so the message is not shown
    quiet = contextlib.redirect_stdout(io.StringIO()) if backend == "torch" else contextlib.nullcontext()
    with quiet:
        import trellis.modules.attention.full_attn as full_attn
        from trellis import models
        from trellis.modules import sparse
        import trellis.modules.sparse.conv  # noqa: F401  (prints the spconv algorithm on import)
    if full_attn.BACKEND == "sdpa":
        full_attn.sdpa = _sdpa_contiguous
    _TRELLIS = types.SimpleNamespace(models=models, sparse=sparse, backend=backend, root=root)
    return _TRELLIS


def _download(repo, name):
    """(config path, weights path) of ``ckpts/<name>`` in a Hugging Face repo (cached; offline with HF_HUB_OFFLINE=1)."""
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name + ".json"), hf_hub_download(repo, name + ".safetensors")


def _load_model(models, repo, name, device):
    from safetensors.torch import load_file
    cfg_path, w_path = _download(repo, name)
    with open(cfg_path) as f:
        cfg = json.load(f)
    model = getattr(models, cfg["name"])(**cfg["args"])
    missing, unexpected = model.load_state_dict(load_file(w_path), strict=False)
    assert not unexpected and not [m for m in missing if not m.endswith("pos_emb")], (missing, unexpected)
    return model.to(device).eval()


class TrellisText:
    """The two flow models of TRELLIS-text, the occupancy and Gaussian decoders and the CLIP text encoder
    (the mesh decoder is loaded on first use)."""

    def __init__(self, model_id=MODEL_ID, device="cuda", trellis_root=None, backend="torch"):
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer, CLIPTextModel
        tr = import_trellis(trellis_root, backend)
        self.device = device
        self._models = tr.models
        self.sparse_tensor = tr.sparse.SparseTensor
        with open(hf_hub_download(model_id, "pipeline.json")) as f:
            self.pipe_cfg = json.load(f)["args"]
        self._loc = {k: self._locate(model_id, p) for k, p in self.pipe_cfg["models"].items()}
        self.ss_flow = _load_model(tr.models, *self._loc["sparse_structure_flow_model"], device)
        self.ss_dec = _load_model(tr.models, *self._loc["sparse_structure_decoder"], device)
        self.slat_flow = _load_model(tr.models, *self._loc["slat_flow_model"], device)
        self.gs_dec = _load_model(tr.models, *self._loc["slat_decoder_gs"], device)
        self.mesh_dec = None
        norm = self.pipe_cfg["slat_normalization"]
        self.slat_mean = torch.tensor(norm["mean"], device=device)[None]
        self.slat_std = torch.tensor(norm["std"], device=device)[None]
        name = self.pipe_cfg["text_cond_model"]
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.text_model = CLIPTextModel.from_pretrained(name).to(device).eval()
        self.null_cond = self.encode_text([""])

    @staticmethod
    def _locate(model_id, path):
        """pipeline.json model path -> (repo, ckpts/<name>)."""
        if path.startswith("JeffreyXiang/"):
            return DECODER_ID, path.split("/", 2)[2]
        return model_id, path

    @torch.no_grad()
    def encode_text(self, texts):
        enc = self.tokenizer(texts, max_length=77, padding="max_length", truncation=True, return_tensors="pt")
        return self.text_model(input_ids=enc["input_ids"].to(self.device)).last_hidden_state

    @torch.no_grad()
    def decode_occupancy(self, z):
        """(1, 8, 16, 16, 16) structure latent -> (64, 64, 64) occupancy logits."""
        return self.ss_dec(z)[0, 0].float()

    @torch.no_grad()
    def decode_gaussians(self, feats_norm, coords):
        """Normalized latent (N, 8) on voxels (N, 4) -> TRELLIS ``Gaussian`` (32 Gaussians per voxel)."""
        slat = self.sparse_tensor(feats=feats_norm * self.slat_std + self.slat_mean, coords=coords)
        return self.gs_dec(slat)[0]

    @torch.no_grad()
    def decode_mesh(self, feats_norm, coords):
        """Normalized latent -> TRELLIS ``MeshExtractResult`` (FlexiCubes mesh with vertex colors)."""
        if self.mesh_dec is None:
            self.mesh_dec = _load_model(self._models, *self._loc["slat_decoder_mesh"], self.device)
        slat = self.sparse_tensor(feats=feats_norm * self.slat_std + self.slat_mean, coords=coords)
        return self.mesh_dec(slat)[0]
