"""Speech editing with F5-TTS: the source is warped on the time axis to the target timing, and only the changed span
is coupled.

Settings of the paper (Supp. "Other generators and tasks", Speech): both copies use F5's 32 steps with sway sampling
(-1) and guidance 2; the region is the span of the changed words from wav2vec2 forced alignment, widened by 0.1 s;
outside the region the start is 0.919 (the first free grid step is 0.904); scaling back at t_r = 0.7 with its floor
capped at 0.15; agreement gate (2, 4) and last step kappa = c (1 - M).

Canvas and conditions: one mel sequence [reference | warped source]. The reference is another sentence of the same
speaker (F5's in-context condition, shared by both copies). The text condition is reference text + source transcript
for the source copy and reference text + target transcript for the target copy. The warp (as in moving to a point,
on the time axis): every changed span is stretched linearly to its new length (the byte-count difference times the
source's frames per byte, as F5 estimates durations) and the frames after it are shifted; an edit without word changes
(a rate edit, `speed`) stretches the whole sentence. Both copies then use the warped length as their duration.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
import yaml

from . import f5 as FC
from .align import Aligner, edit_ops, to16k, words_only
from .coupling import coupled_edit

T_STEPS = 32           # F5 inference default (32 steps, sway -1)
GUIDANCE = 2.0         # F5 inference default (cfg_strength); the same for both copies
T0 = 0.919             # start time outside the region
T_R = 0.7              # scaling back
AGREE = (2.0, 4.0)
CAP = 0.15             # cap of the scaling-back floor (mel scale)
GATE = (2.0, 4.0)
DIL = 0.10             # the region is widened by DIL seconds on both sides
POOL = 9               # time average of the scaling back and the gate (frames, about 96 ms)
M_BLUR = 3             # softening of M (frames)


def load_editor(model_id=FC.HF_REPO, *, device="cuda", deterministic=True):
    """Load F5-TTS v1 Base (float32) + Vocos and the wav2vec2 aligner. deterministic: torch's deterministic algorithms
    (repeatable runs). Returns SpeechEditor."""
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    f5 = FC.F5Editor(model_id, device=device)
    return SpeechEditor(f5=f5, aligner=Aligner(device=device))


@dataclass
class SpeechEditor:
    f5: FC.F5Editor
    aligner: Aligner

    @property
    def device(self):
        return self.f5.device


@dataclass
class SpeechSource:
    """A source sentence with its reference: RMS-normalized waveforms, F5 mels, room tone and word alignment."""
    text: str
    ref_text: str
    ref: np.ndarray
    src: np.ndarray
    mref: torch.Tensor
    msrc: torch.Tensor
    sil: torch.Tensor
    words: list

    @property
    def Lr(self):
        return self.mref.shape[1]

    @property
    def Ls(self):
        return self.msrc.shape[1]


@dataclass
class SpeechEditResult:
    wav: np.ndarray            # (n,) float32 at 24 kHz
    mel: torch.Tensor          # (1, frames, 100) F5 log-mel of the edited sentence
    info: dict = field(default_factory=dict)


def load_wav(path):
    import librosa
    w, _ = librosa.load(str(path), sr=FC.SR, mono=True)
    return w.astype(np.float32)


def room_tone(mel):
    """Channel-wise median of the quietest 10% of the source frames (by frame mean)."""
    e = mel[0].mean(-1)
    k = max(3, int(0.1 * e.numel()))
    idx = e.argsort()[:k]
    return mel[0, idx].median(0).values.view(1, 1, -1)


def frames(sec):
    return int(round(sec * FC.FPS))


def _speech(audio, what):
    if isinstance(audio, (str, os.PathLike)):
        return load_wav(audio)
    w = np.asarray(audio, np.float32)
    if w.ndim != 1 or w.size == 0:
        raise ValueError(f"{what}: expected a path or a mono (n,) array at {FC.SR} Hz, got shape {w.shape}")
    return w


def prepare_source(ed, audio, text, reference_audio, reference_text):
    """Source speech (path or mono (n,) float32 at 24 kHz) with its transcript, and a reference sentence of the same
    speaker with its transcript -> SpeechSource (reusable across edits and seeds). Transcripts are plain text; numbers
    and symbols are best written as words."""
    for what, t in (("text", text), ("reference_text", reference_text)):
        if not words_only(t or ""):
            raise ValueError(f"{what} has no words: {t!r}")
    f5 = ed.f5
    ref = _speech(reference_audio, "reference_audio")
    src = _speech(audio, "audio")
    ref, _ = f5.norm_rms(ref)
    src, _ = f5.norm_rms(src)
    mref, msrc = f5.mel(ref), f5.mel(src)
    return SpeechSource(text=text, ref_text=f5.ref_text_fix(reference_text), ref=ref, src=src, mref=mref, msrc=msrc,
                        sil=room_tone(msrc), words=ed.aligner.align(to16k(src), text))


def read_cases(paths):
    """YAML case files (lists of entries with name, input_audio, source_text, reference_audio, reference_text,
    target_text[, speed, seed]) -> {name: case}, order preserved. input_audio and reference_audio are resolved
    relative to the YAML file."""
    cases = {}
    for p in ([paths] if isinstance(paths, (str, os.PathLike)) else paths):
        root = Path(p).resolve().parent
        with open(p) as f:
            entries = yaml.safe_load(f)
        for c in entries:
            for k in ("input_audio", "reference_audio"):
                if k in c:
                    c[k] = str(root / c[k])
            cases[c["name"]] = c
    return cases


def warp_source(source, ops, S_tar, src_text):
    """Warp of the source mel on the time axis: each edit span [t0, t1] is stretched linearly to its new length and
    the frames after it are shifted; without word edits (rate) the whole sentence is stretched to S_tar.
    Returns (warped source mel (1, L', 100), [(a', b')] warped edit spans in frames from the source start)."""
    m = source.msrc
    Ls = source.Ls

    def stretch(seg, n):
        n = max(1, int(n))
        if seg.shape[1] == 0:
            return source.sil.expand(1, n, FC.N_MEL)
        return Fn.interpolate(seg.permute(0, 2, 1), size=n, mode="linear", align_corners=True).permute(0, 2, 1)
    if not ops:
        return stretch(m, S_tar).contiguous(), [(0, S_tar)]
    fpb = Ls / max(1, len(src_text.encode()))
    parts, spans, off, pos = [], [], 0, 0
    for o in sorted(ops, key=lambda o: o["t0"]):
        a, b = max(off, frames(o["t0"])), max(off, frames(o["t1"]))
        b = min(b, Ls)
        a = min(a, b)
        db = len(" ".join(o["tar"]).encode()) - len(" ".join(o["src"]).encode()) + (1 if o["op"] == "insert" else 0) \
            - (1 if o["op"] == "delete" else 0)
        new = max(frames(0.04), (b - a) + int(round(db * fpb)))
        parts.append(m[:, off:a])
        pos += a - off
        parts.append(stretch(m[:, a:b], new))
        spans.append((pos, pos + new))
        pos += new
        off = b
    parts.append(m[:, off:])
    return torch.cat(parts, 1).contiguous(), spans


def build_canvas(f5, source, tar_text, speed):
    """Canvas [reference | warped source], the audio condition (the reference frames, shared by both copies) and the
    text conditions. speed applies only to a rate edit (target transcript equal to the source's)."""
    src_text = source.text
    Lr, Ls = source.Lr, source.Ls
    if not words_only(tar_text or ""):
        raise ValueError(f"target_text has no words: {tar_text!r}")
    S_tar = int(round(Ls * len(tar_text.encode()) / len(src_text.encode()) / speed))
    ops = edit_ops(src_text, tar_text, source.words)
    if ops and speed != 1.0:
        raise ValueError("speed applies only to a rate edit (target_text equal to the source transcript); "
                         "with changed words the new timing comes from the words themselves")
    msrc, spans_w = warp_source(source, ops, S_tar, src_text)
    Ls = S_tar = msrc.shape[1]
    N = Lr + Ls
    dev = f5.device
    X = torch.cat([source.mref, msrc], 1).contiguous()
    held = torch.zeros(1, N, 1, device=dev)
    held[:, :Lr] = 1
    cond = torch.where(held > 0.5, X, torch.zeros_like(X))
    return dict(X=X, held=held, cond=cond, N=N, S_tar=S_tar, ops=ops, spans_w=spans_w,
                ids_s=f5.text_ids(source.ref_text + src_text), ids_t=f5.text_ids(source.ref_text + tar_text))


def region(cv, Lr):
    """(N,) bool region: the warped edit spans widened by DIL; every generated frame when no word changes (rate)."""
    N = cv["N"]
    R = torch.zeros(N, dtype=torch.bool)
    if not cv["ops"]:
        R[Lr:] = True
        return R
    for a_, b_ in cv["spans_w"]:
        R[max(Lr, Lr + a_ - frames(DIL)):min(N, Lr + b_ + frames(DIL))] = True
    return R


def soft(R, blur=M_BLUR):
    m = R.float()[None, None]
    r = 3 * blur
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / blur) ** 2)
    k = k / k.sum()
    m = Fn.conv1d(Fn.pad(m, (r, r), mode="replicate"), k.view(1, 1, -1))[0, 0]
    return torch.maximum(m, R.float()).clamp(0, 1)


@torch.no_grad()
def edit_speech(ed, source, target_text, speed=1.0, seed=0):
    """Edit a sentence. source: SpeechSource from prepare_source; target_text: the new transcript; speed:
    speaking-rate factor (> 1 faster) of a rate edit, where target_text equals the source transcript (a ValueError
    is raised when both the words and the speed change). Returns SpeechEditResult (wav, mel, info with the edit
    operations and the region on the output frames)."""
    f5 = ed.f5
    cv = build_canvas(f5, source, target_text, speed)
    Lr = source.Lr
    v_pair = f5.make_v_pair(cv["cond"], cv["ids_s"], GUIDANCE, cv["cond"], cv["ids_t"], GUIDANCE)
    R = region(cv, Lr)
    pm = R.float().view(1, -1, 1).to(f5.device)
    M = (soft(R).view(1, -1, 1).to(f5.device) * (1 - cv["held"]))
    z = coupled_edit(v_pair, cv["X"], f5.sigmas(T_STEPS), pm, M, seed * 1000, cv["held"],
                     t0=T0 + 1e-6, t_r=T_R, agree=AGREE, cap=CAP, gate=GATE, pool=POOL)
    out = z[:, Lr:Lr + cv["S_tar"]]
    info = dict(seed=seed, source_text=source.text, target_text=target_text, speed=speed, steps=T_STEPS,
                guidance=GUIDANCE, t0=T0, ops=cv["ops"], frames=int(out.shape[1]), R=R[Lr:].int().tolist(),
                R_frac=round(float(R[Lr:].float().mean()), 3))
    return SpeechEditResult(wav=f5.vocode(out), mel=out, info=info)


edit = edit_speech
