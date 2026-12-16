"""Video editing with UltraEdit on Wan2.1-T2V-1.3B: attention region, moving support, and one coupled trajectory.

    from ultraedit.video import load_editor, read_frames, edit_video
    ed = load_editor()
    res = edit_video(ed, read_frames("clip.mkv"), "An orange tabby cat sitting on a wooden floor.",
                     "An orange tabby cat lying on its side on a wooden floor.", subject="cat")
    res.frames                             # uint8 (F, 480, 832, 3)

Settings: 832 x 480, 16 steps on Wan's shifted grid (shift 3), true classifier-free guidance
5 on both copies with Wan's default negative prompt, region from the cross-attention of layers 2-19, agreement gate
(k1, k2) = (2, 4), background start time 0.919, scaling back once at t_r = 0.7.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import region as RG
from .coupling import coupled_edit
from .model import prompt_clean

STEPS = 16
SHIFT = 3.0
CFG = 5.0
T0_OUTSIDE = 0.919                 # start time of the background (outside the region)
T_SCALE_BACK = 0.7                 # t_r
AGREE = (2.0, 4.0)                 # (k1, k2) of the scaling back
AGREE_CAP = 0.25                   # upper bound of the scaling back's reference level
GATE = (2.0, 4.0)                  # (k1, k2) of the agreement gate
ATTN_LAYERS = frozenset(range(2, 20))
DIFFUSE = 0.5
PROBE_TIMES = (0.7, 0.5)
GROW_TAU = 0.6                     # threshold floor of the region growth during the layout phase
GROW_RING = 3                      # the region grows only within this many latent pixels of itself
# "every_step": the scaling back is also applied at the first grid step after each of these times (on the 16-step grid:
# t = 0.929, 0.900, 0.868, 0.833, 0.794, 0.750, then t_r = 0.700, i.e. at every step of the layout phase after t = 0.95).
SCALE_BACK_EARLY = (0.929, 0.9, 0.869, 0.834, 0.795, 0.75)
SCALE_BACK_MODES = ("once", "every_step")


@dataclass
class VideoEditResult:
    frames: np.ndarray                         # uint8 (F, H, W, 3)
    region: torch.Tensor                       # final region mu, (1, 1, F', H/8, W/8)
    support: torch.Tensor                      # final moving support M, same shape
    info: dict = field(default_factory=dict)


@torch.inference_mode()
def edit_video(editor, frames, source_prompt, target_prompt, subject, subject_target=None, seed=0, scale_back="once",
               latent=None):
    """Edit a video.

    frames:          uint8 (F, H, W, 3) source video, F = 4k + 1, H and W multiples of 16 (the examples are 832 x 480
                     at 16 fps, the resolution Wan2.1-T2V-1.3B generates).
    source_prompt / target_prompt: descriptions of the source and of the wanted result (one changed phrase is typical).
    subject / subject_target: the subject phrase in each prompt (its words seed the region; default: the same phrase).
    seed:            step noise uses `seed`, the forward path seed * 1000 + 999, the attention probes seed * 1000 + 77.
    scale_back:      "once" (default): scaling back at t_r = 0.7 only.
                     "every_step": scaling back at every grid step from t = 0.929 down to t_r (seven times). Tokens of the
                     region where the source and target clean estimates agree are returned to the source repeatedly
                     during the layout phase, which keeps the subject's position, size and motion. Use it for edits
                     that keep the subject's pose and motion (color, material, age, a swap that keeps the motion);
                     keep "once" for pose and action edits, where early agreement only means the new pose has not formed.
    latent:          optional precomputed `editor.encode_video(frames)` (to reuse it across edits of one clip).
    """
    if scale_back not in SCALE_BACK_MODES:
        raise ValueError(f"scale_back must be one of {SCALE_BACK_MODES}, got {scale_back!r}")
    n, h, w = frames.shape[:3]
    if (n - 1) % 4 or h % 16 or w % 16:
        raise ValueError(f"frames must be (4k + 1, H, W, 3) with H and W multiples of 16 (e.g. 41 x 480 x 832), "
                         f"got {tuple(frames.shape)}")
    ed = editor
    dev = ed.device
    rec = ed.rec
    X = ed.encode_video(frames) if latent is None else latent
    src_p, tar_p = prompt_clean(source_prompt), prompt_clean(target_prompt)
    subject_target = subject_target or subject
    _, _, Fl, H, W = X.shape
    sig = ed.sigmas(STEPS, SHIFT)
    v_pair = ed.velocity_pair(src_p, tar_p, CFG, CFG)

    # region mu and moving support M from the cross-attention on the noised source (two probes per copy)
    ts = RG.token_sets(ed.tokenizer, src_p, tar_p, subject, subject_target)
    rec.capture = RG.capture_spec(ts, layers=ATTN_LAYERS)
    grid = (Fl, H // 2, W // 2)
    es, et = ed.embed(src_p), ed.embed(tar_p)
    g = torch.Generator(device=dev).manual_seed(seed * 1000 + 77)
    n_probe = torch.randn(X.shape, generator=g, device=dev)
    maps = {"src": [], "tar": []}
    for tp in PROBE_TIMES:
        zp = (1 - tp) * X + tp * n_probe
        for br, e in (("src", es), ("tar", et)):
            rec.reset()
            ed.velocity(zp, tp, e, CFG, br)
            a = rec.mean(br)
            if a is not None:
                maps[br].append(a)
    acc_s = torch.stack(maps["src"]).mean(0) if maps["src"] else None
    acc_t = torch.stack(maps["tar"]).mean(0) if maps["tar"] else None
    parts = dict(obj=RG.region_map(acc_s, ts, "src", ["subj"], grid, diffuse=DIFFUSE),
                 gone=RG.region_map(acc_s, ts, "src", ["edit"], grid, diffuse=DIFFUSE),
                 new=RG.region_map(acc_t, ts, "tar", ["edit"], grid, diffuse=DIFFUSE))
    avail = [RG.binarize(parts[k]) for k in ("obj", "gone") if parts[k] is not None]
    global_edit = False
    if not avail and parts["new"] is not None:          # no source word located: the new words' map alone
        avail, global_edit = [RG.binarize(parts["new"])], True
    B0 = torch.stack(avail).any(0) if avail else None
    obj_b = RG.binarize(parts["obj"]) if parts["obj"] is not None else B0
    pm = RG.dilate_lat(RG.tok_to_latent(B0, H, W), 2) if B0 is not None else torch.zeros(1, 1, Fl, H, W, device=dev)
    m_lat = RG.tok_to_latent(obj_b, H, W) if obj_b is not None else torch.zeros_like(pm)
    M = RG.soft_support(m_lat, pm)
    info = dict(region_initial=round(float(pm.mean()), 4), support_initial=round(float(M.mean()), 4),
                global_edit=global_edit, seed=seed, scale_back=scale_back)

    # during the trajectory only the target copy is recorded (region growth in the layout phase, t > t_r)
    rec.capture = RG.capture_spec(ts, layers=ATTN_LAYERS, branches=("tar",))
    rec.reset()
    last = {}

    def step_hook(i, t, tn, ev):
        a = rec.mean("tar")
        rec.reset()
        if a is None:
            return
        Tm = RG.region_map(a, ts, "tar", ["subj", "edit"], grid, diffuse=DIFFUSE)
        last["Tm"] = Tm
        if tn <= T_SCALE_BACK + 1e-9 or Tm is None:
            if tn <= T_SCALE_BACK + 1e-9:
                rec.capture = None                     # layout phase over: stop recording
            return
        ring = RG.dilate_lat(pm, GROW_RING)
        pm.copy_(torch.maximum(pm, ring * RG.tok_to_latent(RG.binarize(Tm, GROW_TAU), H, W)))

    def t_r_hook(t, ev):                               # M joins the target's subject + new-word map of the last layout step
        Tm = last.get("Tm")
        if Tm is not None:
            mp = RG.tok_to_latent(RG.binarize(Tm), H, W) * pm
            M.copy_(torch.maximum(M, RG.soft_support(mp, pm)))

    t_start = time.time()
    z = coupled_edit(v_pair, X, sig, pm, M, seed, t0=T0_OUTSIDE + 1e-6, t_r=T_SCALE_BACK, agree=AGREE, cap=AGREE_CAP,
                     gate=GATE, scale_back_times=SCALE_BACK_EARLY if scale_back == "every_step" else (),
                     step_hook=step_hook, t_r_hook=t_r_hook, info=info)
    rec.capture = None
    rec.reset()
    info.update(region_final=round(float(pm.mean()), 4), support_final=round(float(M.mean()), 4),
                edit_seconds=round(time.time() - t_start, 1))
    out = ed.decode(z)
    return VideoEditResult(frames=out, region=pm, support=M, info=info)


edit = edit_video
