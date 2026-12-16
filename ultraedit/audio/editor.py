"""Sound editing with TangoFlux: attention region on the time axis + coupling + start times + agreement gate.

Settings of the paper (Supp. "Other generators and tasks", Sound): both copies use guidance 4.5 on TangoFlux's 25-step
uniform grid; the region comes from probes at t = 0.7 and 0.5; outside the region the start is t0 = 0.919 (the first
free grid step is 0.88); scaling back at t_r = 0.7 with a 3-frame average; agreement gate (2, 4); the last step keeps
the source's detail residual outside the moving support M.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml

from . import region as RG
from .coupling import coupled_edit
from .io import SR, fade, load_audio, normalize_peak, pcm16_roundtrip
from .tangoflux import MAX_DUR, MODEL_ID, TangoFluxEditor, frames_of

T_STEPS = 25             # TangoFlux's default number of steps
GUIDANCE = 4.5           # TangoFlux's default guidance; the same for both copies
T0 = 0.919               # start time outside the region
T_R = 0.7                # scaling back
PROBE_T = (0.7, 0.5)
AGREE, CAP = (2.0, 4.0), 0.25
GATE = (2.0, 4.0)


def load_editor(model_id=MODEL_ID, *, device="cuda", deterministic=True):
    """Load TangoFlux (float32) with the capturing attention processors. deterministic: torch's deterministic
    algorithms (repeatable runs; `import ultraedit` sets CUBLAS_WORKSPACE_CONFIG before torch is imported)."""
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return TangoFluxEditor(model_id, device=device)


@dataclass
class SoundSource:
    wav: np.ndarray            # (2, n) float32 at 44.1 kHz
    latent: torch.Tensor       # (1, N, 64), zero-padded to 30 s
    duration: float            # seconds


@dataclass
class SoundEditResult:
    wav: np.ndarray            # (2, n) float32 at 44.1 kHz, same length as the source
    latent: torch.Tensor       # (1, N, 64) float32
    info: dict = field(default_factory=dict)


def as_stereo(wav):
    """Array at 44.1 kHz -> float32 (2, n): mono (n,) or (1, n) is copied to both channels (as in TangoFlux training);
    the (n, channels) layout of soundfile.read is transposed."""
    w = np.asarray(wav, np.float32)
    if w.ndim == 1:
        w = w[None]
    elif w.ndim == 2 and w.shape[0] > 2 and w.shape[1] <= 2:
        w = w.T
    if w.ndim != 2 or w.shape[0] not in (1, 2) or w.shape[1] == 0:
        raise ValueError(f"expected a mono (n,) or stereo (2, n) / (n, 2) array, got shape {np.shape(wav)}")
    return np.ascontiguousarray(np.repeat(w, 2, 0) if w.shape[0] == 1 else w)


def prepare_source(ed, audio):
    """Path or array at 44.1 kHz (mono or stereo, at most 30 s) -> SoundSource (reusable across edits and seeds).
    Longer clips raise a ValueError: TangoFlux works on clips of at most 30 s, so trim them first."""
    wav = load_audio(audio) if isinstance(audio, (str, os.PathLike)) else as_stereo(audio)
    if wav.shape[1] > int(MAX_DUR * SR):
        raise ValueError(f"the clip is {wav.shape[1] / SR:.1f} s long; TangoFlux edits at most {MAX_DUR:.0f} s "
                         "(trim it, e.g. load_audio(path, duration=30))")
    return SoundSource(wav=wav, latent=ed.encode(wav), duration=wav.shape[1] / SR)


def read_cases(paths):
    """YAML case files (lists of entries with name, input_audio, source_prompt, target_prompt[, subject, seed])
    -> {name: case}, order preserved. input_audio is resolved relative to the YAML file."""
    cases = {}
    for p in ([paths] if isinstance(paths, (str, os.PathLike)) else paths):
        root = Path(p).resolve().parent
        with open(p) as f:
            entries = yaml.safe_load(f)
        for c in entries:
            if "input_audio" in c:
                c["input_audio"] = str(root / c["input_audio"])
            cases[c["name"]] = c
    return cases


@torch.no_grad()
def attention_region(ed, ts, x_src, cs, ct, nvf, seed):
    """Probes: 4 calls (2 noise levels x source / target prompt); returns (R0, binarized subject, diagnostics)."""
    dev = ed.device
    g = torch.Generator(device=dev).manual_seed(seed * 1000 + 77)
    n = torch.randn(x_src.shape, generator=g, device=dev)
    maps = []
    for tp in PROBE_T:
        zp = (1 - tp) * x_src + tp * n
        ed.capture.acc = {}
        ed.velocity(zp, tp, cs, GUIDANCE, "src")
        ed.velocity(zp, tp, ct, GUIDANCE, "tar")
        maps.append(ed.capture.collect())
    tok_diag = RG.select_tokens(maps, ts, nvf)

    def mean_curve(br, sets):
        cs_ = [RG.curve(m.get(br), ts, br, sets, nvf) for m in maps]
        cs_ = [c for c in cs_ if c is not None]
        return torch.stack(cs_).mean(0) if cs_ else None
    parts = dict(obj=mean_curve("src", ["subj"]), gone=mean_curve("src", ["edit"]), new=mean_curve("tar", ["edit"]))
    avail = [RG.binarize(parts[k], nvf) for k in ("obj", "gone") if parts[k] is not None]
    global_edit = False
    if not avail and parts["new"] is not None:
        avail, global_edit = [RG.binarize(parts["new"], nvf)], True
    N = x_src.shape[1]
    B0 = torch.stack(avail).any(0) if avail else torch.zeros(N, dtype=torch.bool)
    obj_b = RG.binarize(parts["obj"], nvf) if parts["obj"] is not None else B0
    R = RG.dilate(B0, RG.DIL)
    R[nvf:] = False
    return R, obj_b, dict(global_edit=global_edit, tokens=tok_diag)


@torch.no_grad()
def edit_sound(ed, source, source_prompt, target_prompt, subject=None, seed=0):
    """Edit a sound clip. source: SoundSource from prepare_source; subject: the edited sound source word(s) in the
    prompts (e.g. "dog"), used for the region. Returns SoundEditResult (wav, latent, info with the region R0, the
    final region R and the moving support M on the latent frames)."""
    dev = ed.device
    x_src, dur = source.latent, source.duration
    N = x_src.shape[1]
    nvf = min(frames_of(dur), N)
    valid = torch.zeros(N, dtype=torch.bool)
    valid[:nvf] = True
    v_pair = ed.make_v_pair(source_prompt, target_prompt, dur, GUIDANCE, GUIDANCE)
    sig = ed.sigmas(T_STEPS)
    ts = RG.token_sets(ed.tokenizer, source_prompt, target_prompt, subject)
    info = dict(seed=seed, source_prompt=source_prompt, target_prompt=target_prompt, subject=subject,
                duration=dur, frames=nvf, steps=T_STEPS, guidance=GUIDANCE, t0=T0,
                words=dict(src_subj=RG.words_of(ts, "src", ["subj"]), src_edit=RG.words_of(ts, "src", ["edit"]),
                           tar_subj=RG.words_of(ts, "tar", ["subj"]), tar_edit=RG.words_of(ts, "tar", ["edit"])))
    ed.capture.tokens = RG.capture_tokens(ts)
    try:
        R0, obj_b, rinfo = attention_region(ed, ts, x_src, v_pair.cs, v_pair.ct, nvf, seed)
        info.update(rinfo)
        info["R0"] = R0[:nvf].int().tolist()
        pm = RG.as_mask(R0, dev).clone()
        M = (RG.as_mask(RG.soft(obj_b), dev) * pm).clone()
        st = dict(last_tar=None)

        def step_hook(i, t, tn, ev):           # layout steps: the region grows with the target copy's attention
            maps = ed.capture.collect()
            if tn <= T_R + 1e-9:
                return
            Tm = RG.curve(maps.get("tar"), ts, "tar", ["subj", "edit"], nvf)
            st["last_tar"] = Tm
            if Tm is None:
                return
            Rb = pm[0, :, 0].cpu() > 0.5
            ring = RG.dilate(Rb, RG.RING)
            Rn = Rb | (ring & RG.binarize(Tm, nvf, RG.TAU_GROW))
            Rn[nvf:] = False
            pm.copy_(RG.as_mask(Rn, dev))

        def tr_hook(t, ev):                    # at t_r: M also covers the target copy's preview of the subject
            Tm = st["last_tar"]
            if Tm is None:
                return
            mp = RG.binarize(Tm, nvf) & (pm[0, :, 0].cpu() > 0.5)
            M.copy_(torch.maximum(M, RG.as_mask(RG.soft(mp), dev) * pm))
        ed.capture.acc = {}
        z = coupled_edit(v_pair, x_src, sig, pm, M, seed * 1000, valid=RG.as_mask(valid, dev), t0=T0 + 1e-6,
                         t_r=T_R, agree=AGREE, cap=CAP, gate=GATE, step_hook=step_hook, tr_hook=tr_hook)
    finally:
        ed.capture.tokens = None
        ed.capture.acc = {}
    info.update(R=(pm[0, :nvf, 0] > 0.5).int().cpu().tolist(), M=[round(float(a), 3) for a in M[0, :nvf, 0].cpu()],
                R0_frac=round(float(R0.float().sum() / nvf), 3), R_frac=round(float(pm[0, :nvf].mean()), 3))
    wav = ed.decode(z, int(round(dur * SR)))
    return SoundEditResult(wav=wav, latent=z, info=info)


@torch.no_grad()
def generate_source(ed, prompt, seed=0, duration=10.0, steps=50, guidance=4.5):
    """Text-to-audio source clip as used for the generated examples: TangoFlux Euler sampling, 16-bit PCM,
    10 ms fades, peak normalized to -1 dBFS. Returns (2, n) float32 (save it with save_audio)."""
    z = ed.generate(prompt, duration=duration, T=steps, cfg=guidance, seed=seed)
    w = pcm16_roundtrip(ed.decode(z, int(duration * SR)))
    return normalize_peak(fade(w), -1.0)


edit = edit_sound
