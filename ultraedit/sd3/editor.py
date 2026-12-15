"""The UltraEdit editor on Stable Diffusion 3 Medium.

The update is the image editor's: the coupling, the start times, scaling back and the rules of the region mu use the
same code (ultraedit.image.coupling and ultraedit.image.region); only the model calls differ (backbone.py,
attention.py). One edit (16 steps on a shift-3 grid):
  1. region mu and the source-subject mask from SD3's joint attention to the subject / deleted words (4 probe rows,
     conditional row only, maps averaged over the 24 joint blocks);
  2. inside mu: forward SDE path of X_src with the synchronously coupled target, free from t = 1; outside mu:
     independent coupling (fresh noise + ODE step) from t0 = 0.85; both copies at classifier-free guidance 4.5;
     keys and values shared in joint blocks 0-2 (without the FLUX editor's positional weight, which rescales rotary
     positions: SD3 has none);
  3. while t > t_r = 0.7, mu expands following the target copy's attention maps;
  4. at t_r: moving support M = source subject | previewed subject; scaling back inside mu (the step is recomputed);
  5. last step: outside M the source detail residual X_src - x0_src is kept (kappa_T = 1 - M). A zero edit (target
     prompt = source prompt) takes kappa_T = 1, so the output is X_src (the VAE reconstruction of the source).
NFE in transformer rows (each guided call evaluates 2 rows, unconditional and conditional): 16 x 4 + 4 probe rows
+ 4 recomputed at t_r = 72.
The image is edited at its own size, cropped to a multiple of 16; the paper's SD3 edits are 512 x 512.
"""
import time
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F

from ..image import region as RG
from ..image.coupling import forward_sde_path, sample, scale_back_event
from .attention import SHARED_BLOCKS, CoupledAttention, collect, install
from .backbone import MODEL_ID, SD3

NUM_STEPS = 16        # sampling steps
T_R = 0.7             # end of the layout stage (region expansion, moving support, scaling back)
T0 = 0.85             # start time outside mu (inside mu: 1); SD3's released editing start on its 50-step grid
GUIDANCE = 4.5        # classifier-free guidance of both copies
SUBJECT_DIL = 16      # moving support M: subject-mask dilation (pixels), then softened
SCALE_BACK = (2.0, 4.0)   # scaling-back thresholds (multiples of the no-change level)
SCALE_BACK_CAP = 0.25     # cap on the no-change level
PROBE_T = (0.7, 0.5)      # noise levels of the attention probes
TAU, TAU_EXPAND = 0.5, 0.6    # minimum thresholds of the initial region and of the expansion
REGION_DIL, EXPAND_RING = 2, 3   # dilation of mu_0 and width of the expansion ring (latent pixels)


@dataclass
class Editor:
    sd3: SD3
    ctrl: object          # attention controller (ctrl.nfe: transformer rows)

    @property
    def device(self):
        return self.sd3.device


class ImageSource(NamedTuple):
    latent: torch.Tensor   # X_src (1, 16, H/8, W/8) float32
    image: object          # PIL.Image, the decoded source (VAE reconstruction)


@dataclass
class EditResult:
    image: object          # PIL.Image, the edited image
    latent: torch.Tensor   # final latent (1, 16, H, W) float32, before decoding
    info: dict             # region sizes, NFE, timings


def load_editor(model_id=MODEL_ID, *, device="cuda", deterministic=True):
    """Load SD3 Medium (float16) and install the coupled attention processors. deterministic:
    torch.use_deterministic_algorithms (repeatable runs)."""
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    sd3 = SD3(model_id, device=device)
    return Editor(sd3=sd3, ctrl=install(sd3.pipe.transformer))


@torch.inference_mode()
def prepare_source(ed, image):
    """Path or PIL image -> ImageSource(latent=X_src, image=decoded source); reusable across seeds."""
    x_src = ed.sd3.encode_image(image)
    return ImageSource(x_src, ed.sd3.decode(x_src))


def _attention_region(ed, ft, tsets, x_src, seed, H, W, h, w):
    """Attention of subject / deleted words (added words for global edits) on noised source probes -> mu_0 and the
    source-subject mask."""
    ctrl, dev = ed.ctrl, ed.device
    g_probe = torch.Generator(device=dev).manual_seed(seed * 1000 + 77)
    n_probe = torch.randn(x_src.shape, generator=g_probe, device=dev)
    probes = {}
    for tp_ in PROBE_T:
        zp = (1 - tp_) * x_src + tp_ * n_probe
        probes[tp_] = {**RG.probe(ctrl, ft["call_src"], zp, tp_, "src", collect),
                       **RG.probe(ctrl, ft["call_tar"], zp, tp_, "tar", collect)}
    agrid = tuple(ft["grid"])

    def pmap(br, sets):   # mean over the probe maps (maps on the CPU, result on the device)
        ms = [RG.region_map(pr[br], tsets, br, sets, grid=agrid) for pr in probes.values() if br in pr]
        ms = [m for m in ms if m is not None]
        return torch.stack(ms).mean(0).to(dev) if ms else None
    binar = lambda m, tau=TAU: RG.binarize(m.to(dev), tau)
    parts = {k: pmap(br, st) for k, (br, st) in dict(obj=("src", ["subj"]), gone=("src", ["edit"]),
                                                      new=("tar", ["edit"])).items()}
    avail = [binar(parts[k]) for k in ("obj", "gone") if parts[k] is not None]
    global_edit = False
    if not avail and parts["new"] is not None:   # only added words: global edit
        avail = [binar(parts["new"])]
        global_edit = True
    B0 = torch.stack(avail).any(0) if avail else None
    obj_b = binar(parts["obj"]) if parts["obj"] is not None else B0
    if B0 is None or not bool(B0.any()):
        R = torch.zeros(1, 1, H, W, device=dev)   # nothing to edit found: mu is empty
    else:
        R = F.max_pool2d(RG.to_latent(B0, H, W), 2 * REGION_DIL + 1, 1, REGION_DIL)
    m_src = F.interpolate(obj_b[None, None].float(), size=(h, w), mode="nearest")[0, 0] if obj_b is not None \
        else torch.zeros(h, w, device=dev)
    return dict(mu=R, subject_mask=m_src, info=dict(mu_frac_start=round(float(R.mean()), 3), global_edit=global_edit))


@torch.inference_mode()
def edit(ed, case, seed=0, src=None):
    """One edit. case: dict(source_prompt, target_prompt[, subject][, image][, name]); src: result of prepare_source
    (computed from case["image"] if omitted). Returns an EditResult."""
    t_all = time.time()
    sd3, ctrl, dev = ed.sd3, ed.ctrl, ed.device
    nfe0 = ctrl.nfe
    x_src, src_img = src if src is not None else prepare_source(ed, case["image"])
    sp, tp, subject = case["source_prompt"], case["target_prompt"], case.get("subject")
    v_pair, sigmas = sd3.prepare(sp, tp, x_src, NUM_STEPS, GUIDANCE, GUIDANCE)
    ft = v_pair.ft
    t0 = T0 + 1e-6
    H, W = x_src.shape[-2:]
    h, w = src_img.height, src_img.width
    share = CoupledAttention(ft, layers=SHARED_BLOCKS)
    vp = share.wrap(v_pair)
    info = dict(case=case.get("name"), seed=seed, steps=NUM_STEPS, t_r=T_R)
    agrid = tuple(ft["grid"])
    try:
        # ---- 1. region (maps of the subject / edit words are captured along the trajectory)
        tsets = RG.token_sets(ft["tokenizer"], sp, tp, subject)
        ctrl.cap = RG.capture_spec(tsets)
        reg = _attention_region(ed, ft, tsets, x_src, seed, H, W, h, w)
        R, m_src = reg["mu"], reg["subject_mask"]
        info.update(reg["info"])

        # ---- 2. source path and coupling
        x = x_src
        pm = R   # the coupling region is mu itself (the same tensor: it changes with the expansion)
        path = forward_sde_path(x, sigmas, torch.Generator(device=dev).manual_seed(seed * 1000 + 999))
        st = dict(M=RG.soft_latent_mask(m_src, H, W, SUBJECT_DIL) * R)   # moving support M (enlarged at t_r)
        # zero edit: D stays 0 (both copies see the same input) and the last step keeps the full residual too
        zero_edit = sp == tp
        info["zero_edit"] = zero_edit

        def kappa(t, tn):
            """1 along the trajectory; 1 - M at the last step (source detail residual kept outside M); 1 there too
            for a zero edit."""
            c = torch.ones(1, 1, H, W, device=dev)
            return c * (1 - st["M"].to(c)) if tn == 0.0 and not zero_edit else c
        sync = dict(pm=pm, path=path, kappa=kappa)

        # ---- 3. start times: 1 inside mu, t0 outside mu
        hold_out = 1 - pm
        hold = [(hold_out, t0)]

        # ---- 4. after each step: region expansion during the layout stage
        expand_log = []

        def tar_map(log):   # target copy's (subject + added words) map of one step; None without target tokens
            mp = log[-1][1].get("tar") if log else None
            Tm = RG.region_map(mp, tsets, "tar", ["subj", "edit"], grid=agrid) if mp is not None else None
            return Tm.to(dev) if Tm is not None else None

        def expand(i, t, tn, ev):
            if tn <= T_R + 1e-9 or not share.cap_log or abs(share.cap_log[-1][0] - t) > 1e-6:
                return
            Tm = tar_map(share.cap_log)
            if Tm is None:
                return
            ring = F.max_pool2d(R, 2 * EXPAND_RING + 1, 1, EXPAND_RING)
            Rn = torch.maximum(R, ring * RG.to_latent(RG.binarize(Tm, TAU_EXPAND), H, W))
            expand_log.append(dict(t=round(t, 4), frac=round(float(Rn.mean()), 3)))
            R.copy_(Rn)
            hold_out.copy_(1 - R)

        # ---- 5. layout stage: t = 1 -> t_r
        r = sample(x, vp, sigmas, sync, seed=seed * 1000, stop_sigma=T_R, hold=hold, step_hook=expand)
        state = r.state

        # ---- 6. t_r: add the previewed subject to the moving support M
        R_px = F.interpolate(R, size=(h, w), mode="nearest")[0, 0]
        Tm = tar_map(share.cap_log)
        m_p = F.interpolate(RG.binarize(Tm, TAU)[None, None].float(), size=(h, w), mode="nearest")[0, 0] * R_px \
            if Tm is not None else torch.zeros_like(R_px)
        st["M"] = torch.maximum(st["M"], RG.soft_latent_mask(m_p, H, W, SUBJECT_DIL) * R)
        info.update(mu_frac_tr=round(float(R.mean()), 3), expand=expand_log)

        # ---- 7. detail stage: t_r -> 0, scaling back at t_r
        sb_log = {}
        evs = [scale_back_event(T_R, R, x, *SCALE_BACK, cap=SCALE_BACK_CAP, log=sb_log)]
        r_fin = sample(x, vp, sigmas, sync, resume=state, events=evs, hold=hold, step_hook=expand)
        image = sd3.decode(r_fin.out)
    finally:
        ctrl.cap = None   # the attention capture belongs to this edit only
    if sb_log:
        info["scale_back"] = dict(t=round(sb_log["t"], 4), floor=round(sb_log["floor"], 4),
                                  frac_of_mu=round(float(sb_log["w"].sum() / max(float(R.sum()), 1.0)), 3))
    info.update(M_frac=round(float(st["M"].mean()), 3), nfe=ctrl.nfe - nfe0, secs=round(time.time() - t_all, 2))
    return EditResult(image=image, latent=r_fin.out, info=info)
