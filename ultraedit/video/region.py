"""Edit region `mu` and moving support `M` of the video editor, from Wan's own image-to-text cross-attention.

Words: a word-level diff of the umT5 tokens of the source and target prompts gives the subject words (from the
`subject` phrase), the removed / changed source words and the new target words. Their cross-attention maps (layers
2-19, conditional input only) are probed twice on the noised source video (t = 0.7 and 0.5). Each word's map is
normalized by its 0.99 quantile over the whole video, words whose normalized median exceeds 0.5 are dropped as
diffuse, the remaining words are max-combined, smoothed over 3 x 3 tokens within each frame and thresholded at
max(Otsu, 0.5) with one Otsu threshold for the whole video. All spatial operations act frame by frame.
A video token covers 2 x 2 latent pixels of one latent frame.
"""
import difflib
import re

import torch
import torch.nn.functional as F

STOP = {"a", "an", "the", "with", "its", "his", "her", "their", "of", "in", "on", "at", "to", "and", "or", "is", "are",
        "was", "be", "into", "onto", "from", "by", "for", "as", "it", "this", "that", "while", "up", "down", "over", "very"}


def _norm(word):
    w = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", word.lower())
    return re.sub(r"['’]s$", "", w)


def _words(tok, text):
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
    if k.endswith("s"):
        f.add(k[:-1])
    return f


def _content(w):
    return bool(re.search(r"[a-z0-9]", w)) and w not in STOP


def _subject_positions(words, phrase):
    keys = [_norm(w) for w in (phrase or "").split()]
    forms = set().union(*[_forms(k) for k in keys if _content(k)]) if keys else set()
    return sorted(p for w, pos in words if w in forms for p in pos)


def token_sets(tok, src_prompt, tar_prompt, subject=None, subject_tar=None):
    """Token positions of the subject words ("subj") and the edit words ("edit": removed / changed words in the source
    prompt, new words in the target prompt) of each prompt, plus the number of valid tokens."""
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
                tar=dict(subj=_subject_positions(tw, subject_tar or subject), edit=sorted(set(edit)), n_valid=tn),
                pieces=dict(src=sp, tar=tp))


def _recorded(ts, br):
    return sorted(set(p for k, v in ts[br].items() if k != "n_valid" for p in v))


def capture_spec(ts, layers=None, branches=("src", "tar")):
    """Recording spec for `AttentionRecorder.capture`: all subject and edit tokens of the given copies."""
    tok = {}
    for br in branches:
        u = _recorded(ts, br)
        if u:
            tok[br] = torch.tensor(u, dtype=torch.long)
    return dict(tok=tok, n_valid={br: ts[br]["n_valid"] for br in ("src", "tar")}, layers=layers)


def _columns(ts, br, sets):
    want = set(p for s in sets for p in ts[br].get(s, []))
    return [i for i, p in enumerate(_recorded(ts, br)) if p in want]


def region_map(acc, ts, br, sets, grid, q=0.99, diffuse=0.5):
    """acc: (N_tokens, n_recorded) layer-averaged map of copy `br`; grid = (F', Gh, Gw). Max over the words of `sets`
    after per-word 0.99-quantile normalization, words with a normalized median above `diffuse` dropped (no local peak:
    verbs, color words, words split into several pieces). Returns (F', Gh, Gw) in [0, 1], or None."""
    cols = _columns(ts, br, sets)
    if acc is None or not cols:
        return None
    x = acc[:, cols].float()
    x = (x / x.quantile(q, dim=0, keepdim=True).clamp_min(1e-12)).clamp(0, 1)
    if diffuse is not None:
        keep = x.median(0).values <= diffuse
        if not bool(keep.any()):
            return None
        x = x[:, keep]
    return x.max(1).values.view(*grid)


def otsu(x, bins=64):
    """Otsu threshold of a 64-bin histogram (computed on the CPU)."""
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
    """(F', Gh, Gw) normalized map: 3 x 3 average within each frame, threshold max(Otsu over the whole video, tau)."""
    s = F.avg_pool2d(m[:, None].float(), 3, 1, 1, count_include_pad=False)[:, 0]
    return s > max(otsu(s), tau)


def tok_to_latent(b, H, W):
    """(F', Gh, Gw) bool -> (1, 1, F', H, W) float (each token covers 2 x 2 latent pixels)."""
    return F.interpolate(b[None, None].float(), size=(b.shape[0], H, W), mode="nearest")


def dilate_lat(R, r):
    """(1, 1, F', H, W): spatial dilation by r latent pixels within each frame."""
    if r <= 0:
        return R
    y = F.max_pool2d(R[0, 0][:, None], 2 * r + 1, 1, r)[:, 0]
    return y[None, None]


def gauss_blur2d(x, sigma):
    """x: (N, 1, H, W); separable Gaussian with reflect padding."""
    if sigma <= 0:
        return x
    r = max(1, int(round(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def soft_support(m_lat, pm):
    """Moving support from a latent mask (1, 1, F', H, W): dilate by 2 latent pixels, Gaussian blur with a standard
    deviation of 2 latent pixels (in float64), clip to [0, 1], keep inside the region `pm`."""
    m = gauss_blur2d(dilate_lat(m_lat, 2)[0, 0][:, None].double(), 2.0).float()[:, 0][None, None]
    return m.clamp(0, 1) * pm


def region_to_frames(R, n_frames, height, width):
    """(1, 1, F', H, W) latent mask -> (n_frames, height, width) pixel mask (nearest; pixel frame f belongs to latent
    frame 0 if f = 0, else (f + 3) // 4)."""
    up = F.interpolate(R[0].float(), size=(height, width), mode="nearest")[0]
    lab = [0] + [(f + 3) // 4 for f in range(1, n_frames)]
    return up[lab]
