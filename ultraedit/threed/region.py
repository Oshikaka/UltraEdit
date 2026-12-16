"""The region mu on TRELLIS's 16^3 structure tokens: the source's occupancy box, or cross-attention to the text.

Attention region (rules of the image editor, with a 3D normalization):
  * words: the subject phrase (subject words); words removed or replaced in the source prompt and new words in the
    target prompt (edited words; whole-word diff, function words dropped);
  * each word's map is normalized as (x - q50) / (q99 - q50) over the 16^3 grid (about 90 % of the grid is empty,
    so the plain q99 normalization of the image editor has little contrast), clipped to [0, 1], max over words;
  * binarized after a 3 x 3 x 3 mean at max(Otsu, tau);
  * mu_0 = binarized subject map OR binarized removed-word map (new-word map if neither exists), dilated by one token;
  * during the layout steps mu grows by a one-token ring where the target copy's map (subject + new words) exceeds
    max(Otsu, 0.6).
CLIP's tokenizer splits on spaces and punctuation; every BPE piece of a word counts (position 0 = <|startoftext|>).
"""
import difflib
import re

import torch
import torch.nn.functional as F

from .voxels import occupancy16

STOP = {"a", "an", "the", "with", "its", "his", "her", "their", "of", "in", "on", "at", "to", "and", "or", "is", "are",
        "was", "be", "into", "onto", "from", "by", "for", "as", "it", "this", "that", "while", "up", "down", "over", "very"}

TAU, TAU_GROW = 0.5, 0.6     # binarization floors of mu_0 and of the growth
DILATE, RING = 1, 1          # dilation of mu_0 and M; growth ring (tokens)
PROBE_T = (0.7, 0.5)         # noise levels of the probes
BOX_EXPAND = 1.4             # occupancy box enlargement


def _norm(word):
    w = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", word.lower())
    return re.sub(r"['’]s$", "", w)


def words(tok, text):
    """[(normalized word, [token positions])] (split on spaces; positions assigned to words by offset mapping)."""
    enc = tok(text, max_length=77, truncation=True, return_offsets_mapping=True)
    spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    out = [(_norm(text[a:b]), []) for a, b in spans]
    for p, (s, e) in enumerate(enc["offset_mapping"]):
        if e <= s:
            continue
        for k, (a, b) in enumerate(spans):
            if a <= s < b:
                if re.search(r"[A-Za-z0-9]", text[s:e]):
                    out[k][1].append(p)
                break
    return out, len(enc["input_ids"])


def _forms(k):
    f = {k, k + "s", k + "es"}
    if k.endswith("y"):
        f.add(k[:-1] + "ies")
    if k.endswith("ies"):
        f.add(k[:-3] + "y")
    if k.endswith("es"):
        f.add(k[:-2])
    if k.endswith("s"):
        f.add(k[:-1])
    return f


def _content(w):
    return bool(re.search(r"[a-z0-9]", w)) and w not in STOP


def _subject_positions(ws, phrase):
    keys = [_norm(w) for w in (phrase or "").split()]
    forms = set().union(*[_forms(k) for k in keys if _content(k)]) if keys else set()
    return sorted(p for w, pos in ws if w in forms for p in pos)


def token_sets(tok, src_prompt, tar_prompt, subject=None):
    """Token positions of the subject words and of the edited words in both prompts."""
    sw, sn = words(tok, src_prompt)
    tw, tn = words(tok, tar_prompt)
    edit, gone = [], []
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, [w for w, _ in sw], [w for w, _ in tw],
                                                      autojunk=False).get_opcodes():
        if op in ("insert", "replace"):
            edit += [p for w, pos in tw[j0:j1] if _content(w) for p in pos]
        if op in ("delete", "replace"):
            gone += [p for w, pos in sw[i0:i1] if _content(w) for p in pos]
    return dict(src=dict(subj=_subject_positions(sw, subject), edit=sorted(set(gone)), n_valid=sn),
                tar=dict(subj=_subject_positions(tw, subject), edit=sorted(set(edit)), n_valid=tn))


def region_map(m, cols, q=0.99, G=16):
    """m (4096, 77) attention -> (G, G, G) in [0, 1] ((x - q50) / (q99 - q50), max over the words); None without words."""
    if not cols:
        return None
    x = m[:, cols].float()
    hi = x.quantile(q, dim=0, keepdim=True)
    lo = x.median(0, keepdim=True).values
    x = ((x - lo) / (hi - lo).clamp_min(1e-12)).clamp(0, 1)
    return x.max(1).values.view(G, G, G)


def otsu(x, bins=64):
    """Otsu threshold on a histogram (computed on the CPU)."""
    x = x.flatten().float().cpu()
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-8:
        return hi
    p = torch.histc(x, bins, lo, hi)
    p = p / p.sum()
    c = (torch.arange(bins, dtype=x.dtype) + 0.5) / bins * (hi - lo) + lo
    w0, m0 = p.cumsum(0), (p * c).cumsum(0)
    sb = (m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0)).clamp_min(1e-12)
    return float(c[int(sb.argmax())])


def binarize(m, tau=0.5):
    s = F.avg_pool3d(m[None, None].float(), 3, 1, 1, count_include_pad=False)[0, 0]
    return s > max(otsu(s), tau)


def dilate3(b, r):
    return (F.max_pool3d(b.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0) if r > 0 else b.bool()


def box_region(coords, expand=BOX_EXPAND):
    """Bounding box of the source's occupied structure tokens, enlarged ``expand`` times about its center.
    Returns (mu (1, 1, 16, 16, 16), subject (16, 16, 16)), the subject being the occupancy itself."""
    occ = occupancy16(coords)
    idx = occ.nonzero().float()
    lo, hi = idx.min(0).values, idx.max(0).values + 1
    c, h = (lo + hi) / 2, (hi - lo) / 2 * expand
    lo2, hi2 = (c - h).floor().clamp(0, 16).long(), (c + h).ceil().clamp(0, 16).long()
    R = torch.zeros(16, 16, 16, device=occ.device)
    R[lo2[0]:hi2[0], lo2[1]:hi2[1], lo2[2]:hi2[2]] = 1
    return R[None, None], occ.float()


@torch.no_grad()
def attention_region(vel, cap, ts, x, seed):
    """Four probes (two noise levels x the two prompts) at seed * 1000 + 77 -> (mu_0 (1, 1, 16, 16, 16), subject map)."""
    g = torch.Generator(device=x.device).manual_seed(seed * 1000 + 77)
    n = torch.randn(x.shape, generator=g, device=x.device)
    cap.reset()
    cap.on = True
    for tp in PROBE_T:
        z = (1 - tp) * x + tp * n
        vel(z, z, tp)
    cap.on = False
    mp = cap.maps()
    parts = dict(obj=region_map(mp["src"], ts["src"]["subj"]), gone=region_map(mp["src"], ts["src"]["edit"]),
                 new=region_map(mp["tar"], ts["tar"]["edit"]))
    avail = [binarize(parts[k], TAU) for k in ("obj", "gone") if parts[k] is not None]
    if not avail and parts["new"] is not None:
        avail = [binarize(parts["new"], TAU)]
    B0 = torch.stack(avail).any(0) if avail else torch.zeros(16, 16, 16, dtype=torch.bool, device=x.device)
    obj = binarize(parts["obj"], TAU) if parts["obj"] is not None else B0
    R = dilate3(B0, DILATE).float()[None, None]
    return R, obj.float()


def growth_hook(cap, ts, R, M, M_base, t_r):
    """Layout-step growth (attention region): after each step with t_next > t_r, mu grows by a one-token ring where
    the target copy's map (subject + new words) is high, and M = M_base OR (target map AND mu)."""
    def hook(i, t, tn, ev):
        if tn > t_r + 1e-9:
            mp = cap.maps()
            Tm = region_map(mp["tar"], sorted(set(ts["tar"]["subj"] + ts["tar"]["edit"]))) if "tar" in mp else None
            if Tm is not None:
                ring = F.max_pool3d(R, 2 * RING + 1, 1, RING)
                R.copy_(torch.maximum(R, ring * binarize(Tm, TAU_GROW).float()[None, None]))
                M.copy_(torch.maximum(M_base, dilate3(binarize(Tm, TAU), DILATE).float()[None, None] * R))
        cap.reset()
    return hook
