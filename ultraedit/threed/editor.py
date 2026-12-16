"""UltraEdit on TRELLIS-text-xlarge: text-guided editing of 3D assets.

Both rectified-flow stages are coupled (Supp. "3D shapes"): guidance 7.5 for both copies inside TRELLIS's guidance
interval [0.5, 0.95] on its 25-step grid (rescale 3); outside the region mu the start is t0 = 0.818; scaling back at
t_r = 0.7; inside mu the structure stage uses the agreement gate c (floor 0.01) and the last step
kappa = c (1 - M (1 - omega)). The copies are evaluated in separate calls. A zero edit (target prompt = source prompt)
returns the source exactly.

    from ultraedit import threed
    ed = threed.load_editor()                                   # needs TRELLIS_ROOT, see backbone.py
    src = threed.generate_source(ed, "a red sports car with its doors closed", seed=0)
    res = threed.edit(ed, src, "a red sports car with its doors closed", "a blue sports car with its doors closed",
                      region="box", seed=0)
    threed.save_ply(ed, res.asset, "car_blue.ply")

Seeds (as in the image editor): structure stage seed * 1000 (forward path + 999), latent stage seed * 1000 + 1
(forward path + 999, new voxels + 500), attention probes seed * 1000 + 77.
"""
import dataclasses
import os
import time
import warnings

import numpy as np
import torch
import yaml

from . import region as RG
from . import sampling as S
from .backbone import MODEL_ID, TrellisText
from .render import point_cloud, render_views
from .voxels import lift

STEPS, RESCALE = 25, 3.0          # TRELLIS's grid
GUIDANCE = 7.5                    # both copies
GUIDANCE_INTERVAL = (0.5, 0.95)
T0 = 0.818                        # start outside mu (25-step grid point 0.8182; compared with a 1e-3 margin)
T_R = 0.7                         # scaling back
AGREE = (2.0, 4.0)                # scaling back / last-step agreement thresholds (k1, k2)
GATE = (2.0, 4.0)                 # agreement gate thresholds (k1, k2)
REGIONS = ("box", "attention")


@dataclasses.dataclass
class Asset:
    """A TRELLIS asset as latents: structure latent (1, 8, 16, 16, 16), voxels (N, 4) int32 and the normalized
    latent (N, 8) on them."""
    z_ss: torch.Tensor
    coords: torch.Tensor
    slat: torch.Tensor
    prompt: str = ""

    def save(self, path):
        """``.pt`` (torch) or ``.npz`` (compact: voxel coordinates as uint8, latents float32; lossless)."""
        if str(path).endswith(".npz"):
            np.savez_compressed(path, z_ss=self.z_ss.float().cpu().numpy(),
                                coords=self.coords[:, 1:].cpu().numpy().astype(np.uint8),
                                slat=self.slat.float().cpu().numpy(), prompt=np.array(self.prompt))
        else:
            torch.save(dict(z_ss=self.z_ss.cpu(), coords=self.coords.cpu(), slat=self.slat.cpu(), prompt=self.prompt),
                       path)

    @classmethod
    def load(cls, path, device="cuda"):
        if str(path).endswith(".npz"):
            d = np.load(path)
            c = torch.from_numpy(d["coords"].astype(np.int32))
            coords = torch.cat([torch.zeros_like(c[:, :1]), c], 1).contiguous()
            prompt = str(d["prompt"]) if "prompt" in d.files else ""
            z_ss, slat = torch.from_numpy(d["z_ss"]), torch.from_numpy(d["slat"])
            return cls(z_ss.to(device), coords.to(device), slat.to(device), prompt)
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls(d["z_ss"].to(device), d["coords"].to(device), d["slat"].to(device), d.get("prompt", ""))


@dataclasses.dataclass
class EditResult:
    asset: Asset
    region: torch.Tensor        # mu after growth, (1, 1, 16, 16, 16)
    info: dict


class Editor3D:
    """TRELLIS-text with the cross-attention capture installed on the structure flow model."""

    def __init__(self, trellis: TrellisText):
        self.T = trellis
        self.device = trellis.device
        self.cap = S.AttentionCapture(range(28))
        S.install_capture(trellis.ss_flow, self.cap)


def load_editor(model_id=MODEL_ID, *, device="cuda", deterministic=True, trellis_root=None, backend="torch"):
    """Load TRELLIS-text (default TRELLIS-text-xlarge). ``trellis_root``: TRELLIS clone (default $TRELLIS_ROOT);
    ``backend``: "torch" (no compiled extensions; the paper's setting) or "native". ``deterministic``:
    torch.use_deterministic_algorithms (repeatable runs). The editor's functions run under ``torch.no_grad()``; the
    global gradient mode is left unchanged."""
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return Editor3D(TrellisText(model_id, device, trellis_root, backend))


@torch.no_grad()
def generate_source(ed, prompt, seed=0):
    """Generate a source asset with TRELLIS's own sampler (25 steps, guidance 7.5, interval [0.5, 0.95])."""
    r = S.generate(ed.T, prompt, seed, STEPS, GUIDANCE, GUIDANCE_INTERVAL, RESCALE)
    return Asset(r["z_ss"], r["coords"], r["slat"], prompt)


def edit(ed, source, source_prompt, target_prompt, region="box", seed=0, subject=None):
    """Edit ``source`` (an :class:`Asset`) from ``source_prompt`` to ``target_prompt``.

    region: "box" (the source's occupancy box enlarged 1.4 times; the default of the paper's 3D editor) or
    "attention" (cross-attention to the subject and edited words, grown during the layout steps; needs ``subject``,
    the subject phrase of the prompts, e.g. "car").
    """
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}, got {region!r}")
    with warnings.catch_warnings():
        # median(dim) warns that its indices are not deterministic; the editor uses only the values
        warnings.filterwarnings("ignore", message="median CUDA with indices output")
        return _edit(ed, source, source_prompt, target_prompt, region, seed, subject)


@torch.no_grad()
def _edit(ed, source, source_prompt, target_prompt, region, seed, subject):
    T, cap, dev = ed.T, ed.cap, ed.device
    t_start = time.time()
    c_src, c_tar = T.encode_text([source_prompt]), T.encode_text([target_prompt])
    X = source.z_ss.to(dev).float()
    sig = S.tgrid(STEPS, RESCALE)
    vel = S.StructureVelocity(T, c_src, c_tar, GUIDANCE, GUIDANCE, GUIDANCE_INTERVAL, cap=cap)
    ts = RG.token_sets(T.tokenizer, source_prompt, target_prompt, subject)
    attn = region == "attention"
    # ---- structure stage: region and moving support
    if attn:
        R, obj = RG.attention_region(vel, cap, ts, X, seed)
    else:
        R, obj = RG.box_region(source.coords.to(dev))
    R0 = R.clone()
    M_base = RG.dilate3(obj > 0.5, RG.DILATE).float()[None, None] * R0      # moving support: subject (dilated) in mu
    M = M_base.clone()
    hook = RG.growth_hook(cap, ts, R, M, M_base, T_R) if attn else None
    cap.reset()
    cap.on = attn
    t0 = T0 + 1e-3                                                         # first free step = first grid point <= T0
    zs = S.coupled_structure(vel, X, sig, R, M, seed * 1000, t0, t_r=T_R, agree=AGREE, gate=GATE, step_hook=hook)
    cap.on = False
    coords = S.occ_to_coords(T.decode_occupancy(zs))
    # ---- latent stage
    c_src_s = source.coords.to(dev)
    R_src = lift(R[0, 0], c_src_s)
    R_tar = lift(R[0, 0], coords)
    M_tar = lift(M[0, 0], coords) * R_tar
    feats = S.coupled_latent(S.LatentVelocity(T, GUIDANCE_INTERVAL), source.slat.to(dev).float(), c_src_s, coords, sig,
                             c_src, c_tar, (GUIDANCE, GUIDANCE), R_src, R_tar, M_tar, seed * 1000 + 1, t0, t_r=T_R,
                             agree=AGREE)
    info = dict(source_prompt=source_prompt, target_prompt=target_prompt, region=region, seed=seed, subject=subject,
                region_fraction_start=round(float(R0.mean()), 4), region_fraction=round(float(R.mean()), 4),
                voxels=int(coords.shape[0]), seconds=round(time.time() - t_start, 2))
    return EditResult(Asset(zs, coords, feats, target_prompt), R, info)


def decode_gaussians(ed, asset):
    """TRELLIS ``Gaussian`` of an asset (``.save_ply(path)`` writes a standard 3D Gaussian splatting PLY)."""
    return ed.T.decode_gaussians(asset.slat, asset.coords)


def save_ply(ed, asset, path):
    """Write the asset's Gaussians as a 3D Gaussian splatting PLY (y up, as TRELLIS exports it)."""
    decode_gaussians(ed, asset).save_ply(path)


def save_glb(ed, asset, path):
    """Write the asset's FlexiCubes mesh with the decoder's vertex colors as GLB (needs trimesh). The vertex
    colors are coarse; TRELLIS's own GLB export bakes a texture from the Gaussians (CUDA only)."""
    import trimesh
    m = ed.T.decode_mesh(asset.slat, asset.coords)
    col = m.vertex_attrs[:, :3].float().clamp(0, 1).cpu().numpy() if m.vertex_attrs is not None else None
    mesh = trimesh.Trimesh(vertices=m.vertices.float().cpu().numpy(), faces=m.faces.cpu().numpy(), process=False,
                           vertex_colors=None if col is None else np.concatenate(
                               [col * 255, np.full((len(col), 1), 255.0)], 1).astype(np.uint8))
    mesh.export(path)


def views(ed, asset, **kw):
    """Point renders of the asset from the four sides of the paper's figures (see ``render.render_views``)."""
    xyz, rgb = point_cloud(decode_gaussians(ed, asset))
    return render_views(xyz, rgb, **kw)


def read_cases(path):
    """Read a case file: dict(sources={name: dict(prompt, seed, [file], ...)}, edits=[dict(name, source,
    target_prompt, region, seed, [source_prompt], [subject], ...)]). Relative ``file`` paths of the sources are
    resolved against the folder of the case file."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    root = os.path.dirname(os.path.abspath(path))
    for spec in cfg.get("sources", {}).values():
        if spec.get("file"):
            spec["file"] = os.path.join(root, spec["file"])
    return cfg
