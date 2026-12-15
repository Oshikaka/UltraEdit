"""Edit region mu from FLUX's own attention, and mask utilities.

  * Text tokens: the words of the subject phrase (case["subject"]) in the source / target prompts ("subj"); the
    source words deleted or replaced by the target and the new words of the target ("edit"; whole-word difflib
    alignment of the T5 words, function words removed, plurals matched);
  * Probes: on the noised source (1 - t) X_src + t n (t = 0.7, 0.5; n drawn with seed * 1000 + 77), one ordinary call
    each with the source and the target prompt (4 NFE); the cross-attention maps of the single-stream blocks are used;
  * mu_0 = binarize(subject map) | binarize(deleted-word map); if neither exists, the added-word map is used (global
    edit); each map is normalized by its 99th percentile, smoothed 3 x 3 on the token grid, thresholded at
    max(Otsu, 0.5), and the union is dilated by 2 latent pixels;
  * Expansion: while t > t_r, after each step mu absorbs the tokens in a 3-latent-pixel ring around itself where the
    target copy's (subject + added word) map exceeds max(Otsu, 0.6);
  * At t_r, the target copy's (subject + added word) map of the last layout step gives the previewed subject, which
    enlarges the moving support M.
"""
import difflib
import re

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------------- mask utilities
def dilate(m, r):
    """Square dilation of a pixel mask (h, w) by r pixels."""
    return (F.max_pool2d(m[None, None], 2 * r + 1, 1, r)[0, 0] > 0).float() if r > 0 else m


def gauss_blur(x, sigma):
    """x: (C, H, W). Separable Gaussian blur with reflect padding (sigma in grid cells)."""
    if sigma <= 0:
        return x
    r = max(1, int(round(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) / sigma) ** 2)
    k = k / k.sum()
    x = x[None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(x.shape[1], 1, 1, -1),
                 groups=x.shape[1])
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).expand(x.shape[1], 1, -1, 1),
                 groups=x.shape[1])
    return x[0]


def soft_latent_mask(m_px, H, W, dil_px=16, blur=2.0):
    """Soft latent mask (1, 1, H, W) of a pixel mask: dilation by dil_px, area downsampling, Gaussian blur (in latent
    pixels). Used for the moving support M."""
    m = F.interpolate(dilate(m_px, dil_px)[None, None].float(), size=(H, W), mode="area")[0, 0]
    if blur > 0:
        m = gauss_blur(m[None].double(), blur)[0].float()
    return m.clamp(0, 1)[None, None]


def to_latent(m, H, W):
    """(Gh, Gw) token map -> (1, 1, H, W) latent map (each packed token covers 2 x 2 latent pixels)."""
    return F.interpolate(m[None, None].float(), size=(H, W), mode="nearest")


# ------------------------------------------------------------------------------------------------------- text tokens
STOP = {"a", "an", "the", "with", "its", "his", "her", "their", "of", "in", "on", "at", "to", "and", "or", "is", "are",
        "was", "be", "into", "onto", "from", "by", "for", "as", "it", "this", "that", "while", "up", "down", "over",
        "very"}


def _norm(word):
    """Lowercase; strip leading / trailing punctuation and a possessive 's."""
    w = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", word.lower())
    return re.sub(r"['’]s$", "", w)


def _words(tok, text):
    """Words as split by the T5 tokenizer (whitespace-delimited; "snow-covered" is one word): [(normalized word,
    [piece positions])], the pieces, and the number of valid tokens (including </s>). A word's positions skip
    standalone space pieces and pure-punctuation pieces."""
    enc = tok(text, add_special_tokens=True, truncation=True, max_length=512)
    pieces = tok.convert_ids_to_tokens(enc.input_ids)
    spans = {}
    for p, w in enumerate(enc.word_ids()):
        if w is not None:
            spans.setdefault(w, []).append(p)
    words = []
    for w in sorted(spans):
        raw = "".join(pieces[p] for p in spans[w]).replace("▁", "")
        pos = [p for p in spans[w] if re.search(r"[A-Za-z0-9]", pieces[p].replace("▁", ""))]
        words.append((_norm(raw), pos))
    return words, pieces, len(enc.input_ids)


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


def _content(word):
    return bool(re.search(r"[a-z0-9]", word)) and word not in STOP


def _subject_positions(words, phrase):
    keys = [_norm(w) for w in (phrase or "").split()]
    forms = set().union(*[_forms(k) for k in keys if _content(k)]) if keys else set()
    return sorted(p for w, pos in words if w in forms for p in pos)


def token_sets(tok, src_prompt, tar_prompt, subject=None):
    """Positions of the subject tokens ("subj") and edit tokens ("edit") in each prompt's T5 sequence: source edit =
    source words deleted or replaced by the target; target edit = new words (whole-word diff).
    Returns dict(src=dict(subj, edit, n_valid), tar=dict(subj, edit, n_valid), pieces=...)."""
    sw, sp, sn = _words(tok, src_prompt)
    tw, tp, tn = _words(tok, tar_prompt)
    edit, gone = [], []
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, [w for w, _ in sw], [w for w, _ in tw],
                                                      autojunk=False).get_opcodes():
        if op in ("insert", "replace"):
            edit += [p for w, pos in tw[j0:j1] if _content(w) for p in pos]
        if op in ("delete", "replace"):
            gone += [p for w, pos in sw[i0:i1] if _content(w) for p in pos]
    return dict(src=dict(subj=_subject_positions(sw, subject), edit=sorted(set(gone)), n_valid=sn),
                tar=dict(subj=_subject_positions(tw, subject), edit=sorted(set(edit)), n_valid=tn),
                pieces=dict(src=sp, tar=tp))


def capture_spec(ts, layers=None):
    """ctrl.cap for attention.py: each branch captures the union of all its token positions (column order = the
    sorted union)."""
    tok = {}
    for br in ("src", "tar"):
        u = sorted(set(p for k, v in ts[br].items() if k != "n_valid" for p in v))
        if u:
            tok[br] = torch.tensor(u, dtype=torch.long)
    return dict(tok=tok, n_valid={br: ts[br]["n_valid"] for br in ("src", "tar")}, layers=layers, acc={})


def columns(ts, br, sets):
    u = sorted(set(p for k, v in ts[br].items() if k != "n_valid" for p in v))
    want = set(p for s in sets for p in ts[br].get(s, []))
    return [i for i, p in enumerate(u) if p in want]


# -------------------------------------------------------------------------------------------------- attention maps
def region_map(m, ts, br, sets, grid=None, q=0.99):
    """(Gh, Gw) map in [0, 1] for the token sets `sets` from a captured map m (N_img, n_tokens): each token's map is
    divided by its q-quantile over the image, then the maximum over tokens is taken. None when no token is
    selected."""
    cols = columns(ts, br, sets)
    if not cols:
        return None
    x = m[:, cols].float()
    x = x / x.quantile(q, dim=0, keepdim=True).clamp_min(1e-12)
    x = x.clamp(0, 1)
    x = x.max(1).values
    if grid is None:
        G = int(round(x.numel() ** 0.5))
        grid = (G, G)
    return x.view(*grid)


def otsu(x, bins=64):
    """Otsu threshold on a histogram. Computed on the CPU, since floating-point histc on the GPU has no deterministic
    implementation."""
    x = x.flatten().float().cpu()
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-8:
        return hi
    p = torch.histc(x, bins, lo, hi)
    p = p / p.sum()
    c = (torch.arange(bins, device=x.device, dtype=x.dtype) + 0.5) / bins * (hi - lo) + lo
    w0, m0 = p.cumsum(0), (p * c).cumsum(0)
    sb = (m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0)).clamp_min(1e-12)
    return float(c[int(sb.argmax())])


def binarize(m, tau=0.5):
    """Mask of a quantile-normalized map: 3 x 3 smoothing, threshold max(Otsu, tau)."""
    s = F.avg_pool2d(m[None, None].float(), 3, 1, 1, count_include_pad=False)[0, 0]
    return s > max(otsu(s), tau)


def probe(ctrl, call, z, sigma, branch, collect):
    """One ordinary transformer call without sharing on latent z at noise level sigma, capturing attention maps:
    {(branch, block group): map}."""
    assert ctrl.cap is not None
    ctrl.cap["acc"] = {}
    ctrl.queue = [f"probe_{branch}"]
    call(z, sigma)
    ctrl.queue = []
    return collect(ctrl)
