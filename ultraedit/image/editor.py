"""The UltraEdit image editor on FLUX.1-dev: spatially adaptive coupling + source anchoring on one trajectory.

One edit (16 steps):
  1. Edit region mu and the source-subject mask from FLUX's own attention (4 probe calls, region.py);
  2. inside mu: the source copy follows a forward SDE path of X_src and the target copy is synchronously coupled to it
     (kappa = 1), free from t = 1;
     outside mu: independent coupling (fresh noise + ODE step), starting at t0 = 0.919 (on the source before that);
     both copies use their own prompt at distilled guidance 3.5, 2 NFE per step, with coupled K,V attention;
  3. while t > t_r = 0.7 (layout stage), mu expands following the target copy's attention maps;
  4. at t_r: the moving support M = source subject | previewed subject (target attention of the last layout step);
     scaling back: inside mu, where the two copies already agree, D <- (1 - w) D (the step is recomputed, 2 NFE);
  5. last step: outside M the source detail residual X_src - x0_src is kept (kappa_T = 1 - M); inside M the target's
     own estimate is used. A zero edit (target prompt = source prompt, source not replaced by a hook) takes
     kappa_T = 1, so the output is X_src (the VAE reconstruction of the source).
NFE: 4 probes + 16 x 2 + 2 recomputed at t_r = 38.
Without a subject phrase, mu is given by the attention of deleted / added words (empty if there are none: then the
whole image uses independent coupling, with coupled attention).
"""
import os
import time
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
import yaml

from . import region as RG
from .attention import CoupledAttention, collect, install
from .coupling import forward_sde_path, sample, scale_back_event
from .flux import MODEL_ID, Flux

NUM_STEPS = 16        # sampling steps
T_R = 0.7             # t_r: end of the layout stage (region expansion, moving support, scaling back)
T0 = 0.919            # start time outside mu (inside mu: 1)
GUIDANCE = 3.5        # distilled guidance of both copies
SUBJECT_DIL = 16      # moving support M: subject-mask dilation (pixels), then softened
SCALE_BACK = (2.0, 4.0)   # scaling-back thresholds (multiples of the no-change level)
SCALE_BACK_CAP = 0.25     # cap on the no-change level
PROBE_T = (0.7, 0.5)      # noise levels of the attention probes
MAP_GROUP = "single"      # block group whose attention maps give the region
TAU, TAU_EXPAND = 0.5, 0.6    # minimum thresholds of the initial region and of the expansion
REGION_DIL, EXPAND_RING = 2, 3   # dilation of mu_0 and width of the expansion ring (latent pixels)


@dataclass
class Editor:
    flux: Flux
    ctrl: object          # attention controller (ctrl.nfe: number of transformer calls)

    @property
    def device(self):
        return self.flux.device


class ImageSource(NamedTuple):
    """Result of prepare_source; unpacks as (latent, image)."""
    latent: torch.Tensor   # X_src (1, 16, H/8, W/8) float32
    image: object          # PIL.Image, the decoded source (the VAE reconstruction)


@dataclass
class EditResult:
    image: object          # PIL.Image, the edited image
    latent: torch.Tensor   # final latent (1, 16, H, W) float32, before decoding
    info: dict             # region sizes, NFE, timings, ...


class EditHooks:
    """Extension points. With edit(..., hooks=None) none is called. Given an object, the methods below are called by
    name (missing methods are skipped); a return value of None means "use the default". All methods of this base
    class are no-ops; subclasses override what they need.

    region(info) -> None | dict
        Called before the trajectory. info: case, seed, x_src, src_img, H, W (latent grid), sigmas, t0 (start time
        outside mu, with the 1e-6 tolerance of the default rule), default (no-argument function returning the default
        region dict(mu, subject_mask, info); calling it costs the 4 probe NFE). A returned dict replaces the region:
          mu             (1, 1, H, W) {0, 1}: edit region (required);
          subject_mask   (h, w) pixel mask of the source subject, which sets the moving support M (default zeros);
          start_time     (1, 1, H, W) per-token start (exit) time tau(x): a token stays on the source while
                         t > tau(x); replaces the default rule (1 inside mu, t0 outside); tokens added to mu by the
                         expansion get 1. `exit_time` is accepted as another name for it;
          no_scale_back  (1, 1, H, W) tokens that scaling back at t_r leaves unchanged (default none).
        The expansion, the previewed subject at t_r and scaling back follow the method.
    source_path(info) -> None | dict
        Called after the region is fixed. info: as above plus mu, subject_mask. The returned dict may contain:
          x     (1, 16, H, W): replaces X_src as the anchor (anchor of the independent coupling, state held before the
                start time, target of scaling back, reference of the last step's residual), e.g. a moved source;
          path  sigma -> (1, 16, H, W): source path inside mu (defined at every grid sigma and at 0; path(0) should
                equal x); default forward_sde_path(x, sigmas, generator seeded with seed * 1000 + 999).
    on_step(i, t, tn, ev)
        Called after each step update (after the region expansion). ev: anchor, z_src, z_tar, x0_src, x0_tar, v_tar,
        z_new (updated state Z = anchor + D), mu (current region), M (current moving support). Read-only, except that
        setting ev["z_set"] replaces the state.
    """

    def region(self, info):
        return None

    def source_path(self, info):
        return None

    def on_step(self, i, t, tn, ev):
        return None


def load_editor(model_id=MODEL_ID, *, device="cuda", deterministic=True):
    """Load FLUX.1-dev (float16) and install the coupled attention processors. deterministic:
    torch.use_deterministic_algorithms (repeatable runs). CUBLAS_WORKSPACE_CONFIG is set
    when ultraedit is imported."""
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    flux = Flux(model_id, device=device)
    return Editor(flux=flux, ctrl=install(flux.pipe.transformer))


@torch.inference_mode()
def prepare_source(ed, image):
    """Path or PIL image -> ImageSource(latent X_src, decoded source image). The result can be reused across seeds and
    edits of the same image."""
    x_src = ed.flux.encode_image(image)
    return ImageSource(x_src, ed.flux.decode(x_src))


def read_cases(paths):
    """YAML case files (lists of entries with name, image, source_prompt, target_prompt[, subject]) -> {name: case},
    order preserved. A relative `image` path is resolved against the folder of its YAML file."""
    cases = {}
    for p in ([paths] if isinstance(paths, (str, bytes, os.PathLike)) else paths):
        base = os.path.dirname(os.path.abspath(p))
        with open(p) as f:
            for c in yaml.safe_load(f) or []:
                c = dict(c)
                img = c.get("image")
                if isinstance(img, str) and not os.path.isabs(img):
                    c["image"] = os.path.normpath(os.path.join(base, img))
                cases[c["name"]] = c
    return cases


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
        ms = [RG.region_map(pr[(br, MAP_GROUP)], tsets, br, sets, grid=agrid) for pr in probes.values()
              if (br, MAP_GROUP) in pr]
        ms = [m for m in ms if m is not None]
        return torch.stack(ms).mean(0).to(dev) if ms else None
    binar = lambda m, tau=TAU: RG.binarize(m.to(dev), tau)
    parts = {k: pmap(br, st) for k, (br, st) in dict(obj=("src", ["subj"]), gone=("src", ["edit"]),
                                                      new=("tar", ["edit"])).items()}
    avail = [binar(parts[k]) for k in ("obj", "gone") if parts[k] is not None]
    global_edit = False
    if not avail and parts["new"] is not None:   # only added words: global edit (style, background, ...)
        avail = [binar(parts["new"])]
        global_edit = True
    B0 = torch.stack(avail).any(0) if avail else None
    obj_b = binar(parts["obj"]) if parts["obj"] is not None else B0
    if B0 is None or not bool(B0.any()):
        R = torch.zeros(1, 1, H, W, device=dev)   # nothing to edit found: mu is empty (independent coupling everywhere)
    else:
        R = F.max_pool2d(RG.to_latent(B0, H, W), 2 * REGION_DIL + 1, 1, REGION_DIL)
    # if obj_b is None, mu is necessarily empty and the subject mask has no effect
    m_src = F.interpolate(obj_b[None, None].float(), size=(h, w), mode="nearest")[0, 0] if obj_b is not None \
        else torch.zeros(h, w, device=dev)
    info = dict(mu_frac_start=round(float(R.mean()), 3), global_edit=global_edit)
    return dict(mu=R, subject_mask=m_src, info=info)


@torch.inference_mode()
def edit(ed, case, seed=0, *, hooks=None, src=None):
    """One edit.

    case: dict(source_prompt, target_prompt[, subject][, image][, name]); `subject` is the phrase of the source prompt
    that names the edited subject. src: result of prepare_source (X_src, source image); if omitted, it is computed
    from case["image"] (path or PIL image). hooks: an EditHooks instance or None. Returns an EditResult."""
    t_all = time.time()
    flux, ctrl, dev = ed.flux, ed.ctrl, ed.device
    nfe0 = ctrl.nfe
    x_src, src_img = src if src is not None else prepare_source(ed, case["image"])
    sp, tp, subject = case["source_prompt"], case["target_prompt"], case.get("subject")
    v_pair, sigmas = flux.prepare(sp, tp, x_src, NUM_STEPS, GUIDANCE, GUIDANCE)
    ft = v_pair.ft
    t0 = T0 + 1e-6
    H, W = x_src.shape[-2:]
    h, w = src_img.height, src_img.width
    share = CoupledAttention(ft)          # coupled K,V attention; its adaptive w is trajectory state
    vp = share.wrap(v_pair)
    info = dict(case=case.get("name"), seed=seed, steps=NUM_STEPS, t_r=T_R)
    agrid = tuple(ft["grid"])
    try:
        # ---- 1. region (subject / edit-word maps are captured along the whole trajectory, for the expansion and t_r)
        t1 = time.time()
        tsets = RG.token_sets(ft["tokenizer"], sp, tp, subject)
        ctrl.cap = RG.capture_spec(tsets)
        cache = {}

        def default():   # computed once (no extra probe NFE if a hook called it and then returned None)
            if "r" not in cache:
                cache["r"] = _attention_region(ed, ft, tsets, x_src, seed, H, W, h, w)
            return cache["r"]
        custom = None
        h_region = getattr(hooks, "region", None) if hooks is not None else None
        if h_region is not None:
            custom = h_region(dict(case=case, seed=seed, x_src=x_src, src_img=src_img, H=H, W=W, sigmas=sigmas,
                                   t0=t0, default=default))
        if custom is None:
            reg = default()
            R, m_src = reg["mu"], reg["subject_mask"]
            info.update(reg["info"])
        else:
            R = custom["mu"].to(dev).float().clone()
            m_src = custom["subject_mask"].to(dev).float() if custom.get("subject_mask") is not None \
                else torch.zeros(h, w, device=dev)
            info.update(custom_region=True, mu_frac_start=round(float(R.mean()), 3))
        no_scale_back = custom.get("no_scale_back") if custom is not None else None
        info["secs_region"] = round(time.time() - t1, 2)

        # ---- 2. source path and coupling
        x = x_src
        path = None
        h_source = getattr(hooks, "source_path", None) if hooks is not None else None
        if h_source is not None:
            s_ = h_source(dict(case=case, seed=seed, x_src=x_src, src_img=src_img, H=H, W=W, sigmas=sigmas, t0=t0,
                               mu=R, subject_mask=m_src))
            if s_ is not None:
                x = s_["x"].to(dev).float() if s_.get("x") is not None else x_src
                path = s_.get("path")
                info["custom_source"] = True
        pm = R   # the coupling region is mu itself (the same tensor: it changes with the expansion)
        if path is None:   # source path: forward SDE path of X, own generator (not the fresh-noise stream)
            path = forward_sde_path(x, sigmas, torch.Generator(device=dev).manual_seed(seed * 1000 + 999))
        st = dict(M=RG.soft_latent_mask(m_src, H, W, SUBJECT_DIL) * R)   # moving support M (enlarged at t_r)
        # zero edit: same prompts, source not replaced. D stays 0 (both copies see the same input) and the last step
        # keeps the full residual too -> the output is X_src
        zero_edit = sp == tp and not info.get("custom_source", False)
        info["zero_edit"] = zero_edit

        def kappa(t, tn):
            """Degree of synchronization: 1 along the trajectory; 1 - M at the last step (source detail residual
            kept outside M, the target's own estimate inside M); 1 there too for a zero edit."""
            c = torch.ones(1, 1, H, W, device=dev)
            return c * (1 - st["M"].to(c)) if tn == 0.0 and not zero_edit else c
        sync = dict(pm=pm, path=path, kappa=kappa)

        # ---- 3. start times: 1 inside mu (free from the start), t0 outside mu
        exit_time = None
        if custom is not None:
            exit_time = custom.get("start_time") if custom.get("start_time") is not None else custom.get("exit_time")
        if exit_time is None:
            hold_out = 1 - pm
            hold, tau = [(hold_out, t0)], None
        else:
            hold_out, tau = None, exit_time.to(dev).float().clone()
            hold = [(torch.ones_like(R), tau)]

        # ---- 4. after each step: region expansion during the layout stage; user on_step
        expand_log = []

        def tar_map(log):   # target copy's (subject + added words) map of one step; None without target tokens
            mp = log[-1][1].get(("tar", MAP_GROUP)) if log else None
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
            new = (Rn > 0.5) & (R < 0.5)
            R.copy_(Rn)
            if hold_out is not None:
                hold_out.copy_(1 - R)
            if tau is not None:
                tau.copy_(torch.where(new, torch.ones_like(tau), tau))
        user_step = getattr(hooks, "on_step", None) if hooks is not None else None

        def step_hook(i, t, tn, ev):
            expand(i, t, tn, ev)
            if user_step is not None:
                ev["mu"], ev["M"] = R, st["M"]
                user_step(i, t, tn, ev)

        # ---- 5. layout stage: t = 1 -> t_r
        t1 = time.time()
        r = sample(x, vp, sigmas, sync, seed=seed * 1000, stop_sigma=T_R, hold=hold, step_hook=step_hook)
        state = r.state
        info["secs_layout"] = round(time.time() - t1, 2)

        # ---- 6. t_r: add the previewed subject to the moving support M
        R_px = F.interpolate(R, size=(h, w), mode="nearest")[0, 0]
        Tm = tar_map(share.cap_log)
        m_p = F.interpolate(RG.binarize(Tm, TAU)[None, None].float(), size=(h, w), mode="nearest")[0, 0] * R_px \
            if Tm is not None else torch.zeros_like(R_px)
        st["M"] = torch.maximum(st["M"], RG.soft_latent_mask(m_p, H, W, SUBJECT_DIL) * R)
        info.update(mu_frac_tr=round(float(R.mean()), 3), expand=expand_log)

        # ---- 7. detail stage: t_r -> 0, scaling back at t_r
        t1 = time.time()
        sb_log = {}
        evs = [scale_back_event(T_R, R, x, *SCALE_BACK, cap=SCALE_BACK_CAP, log=sb_log, exempt=no_scale_back)]
        r_fin = sample(x, vp, sigmas, sync, resume=state, events=evs, hold=hold, step_hook=step_hook)
        info["secs_detail"] = round(time.time() - t1, 2)
        image = flux.decode(r_fin.out)
    finally:   # the attention capture and the sharing state belong to this edit only (also after an exception)
        ctrl.cap = None
        ctrl.queue = []
        ctrl.bank, ctrl.out_ref, ctrl.sims = {}, {}, []
    if sb_log:
        info["scale_back"] = dict(t=round(sb_log["t"], 4), floor=round(sb_log["floor"], 4),
                                  frac_of_mu=round(float(sb_log["w"].sum() / max(float(R.sum()), 1.0)), 3))
    info.update(M_frac=round(float(st["M"].mean()), 3), nfe=ctrl.nfe - nfe0,
                attention_w=[x_["w"] for x_ in share.log], secs=round(time.time() - t_all, 2))
    return EditResult(image=image, latent=r_fin.out, info=info)
