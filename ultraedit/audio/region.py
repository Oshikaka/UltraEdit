"""Edit region (a time span) and moving support M for sound, from TangoFlux's own audio -> text attention.

Word-level token sets follow the image editor (T5 tokenizer, whole-word difflib alignment, function words dropped):
the subject words (`subj`), the removed / replaced source words and the new target words (`edit`). The maps are 1-D:

  * probes: the noised source (1 - t) X + t n at t = 0.7 and 0.5 (n from seed * 1000 + 77), one call per prompt and
    probe (4 calls); attention of audio frames to the chosen T5 tokens in the single-stream blocks, averaged over
    heads and blocks;
  * each token's curve is divided by its 0.99 quantile over the valid frames (clipped to 1), and the maximum over
    tokens is taken; smoothed over 3 frames; threshold max(Otsu, 0.5) (Otsu on the valid frames only);
  * region R0 = binarized(subject) | binarized(removed words), or the new words when neither exists (global edit);
    dilated by DIL frames on both sides;
  * growth: after each layout step, R absorbs frames within RING frames of its border where the target copy's
    (subject + new words) curve exceeds max(Otsu, 0.6);
  * at t_r: the target copy's curve of the last layout step gives a preview of the subject; M = soft(source subject |
    preview) * R.

Two filters, decided once on the probes and kept for the whole trajectory: diffuse tokens (verbs, numerals, adverbs
whose raw curve has q10 / q99 > 0.5) and tokens anti-correlated with the source subject words (e.g. the word-final
piece "s" of "barks", whose attention falls on the silent frames between events) are not used.
"""
import difflib
import re

import torch
import torch.nn.functional as F

DIL, RING, SMOOTH = 4, 3, 3            # frames (one frame = 46 ms)
TAU, TAU_GROW = 0.5, 0.6
M_DIL, M_BLUR = 4, 2.0
DIFFUSE = 0.5                          # tokens whose raw curve has q10 / q99 > DIFFUSE are not used

STOP = {"a", "an", "the", "with", "its", "his", "her", "their", "of", "in", "on", "at", "to", "and", "or", "is", "are",
        "was", "be", "into", "onto", "from", "by", "for", "as", "it", "this", "that", "while", "up", "down", "over", "very"}


# ------------------------------------------------------------------------------------------------------ token sets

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
    """{"src" / "tar": dict(subj=[T5 positions], edit=[positions], n_valid=int), "pieces": {...}}."""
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


def _positions(ts, br):
    return sorted(set(p for k, v in ts[br].items() if k != "n_valid" for p in v))


def capture_tokens(ts):
    """Token sets -> AttentionCapture.tokens."""
    tok = {}
    for br in ("src", "tar"):
        u = _positions(ts, br)
        if u:
            tok[br] = torch.tensor(u, dtype=torch.long)
    return dict(tok=tok, n_valid={br: ts[br]["n_valid"] for br in ("src", "tar")})


def words_of(ts, br, sets):
    want = sorted(set(p for s in sets for p in ts[br].get(s, [])))
    return [ts["pieces"][br][p] for p in want]


# ------------------------------------------------------------------------------------------------------ 1-D maps

def curve(m, ts, br, sets, nv_frames, q=0.99):
    """(N,) curve in [0, 1] of the token sets `sets` from a captured map m (N, n_idx): only tokens kept by
    select_tokens, each divided by its q-quantile over the valid frames, maximum over tokens; 0 beyond the valid
    frames. None when no token is left."""
    keep = ts.get("keep", {}).get(br)
    u = _positions(ts, br)
    want = set(p for s_ in sets for p in ts[br].get(s_, []))
    cols = [i for i, p in enumerate(u) if p in want and (keep is None or p in keep)]
    if not cols or m is None:
        return None
    x = m[:, cols].float()
    xv = x[:nv_frames]
    x = (x / xv.quantile(q, dim=0, keepdim=True).clamp_min(1e-12)).clamp(0, 1)
    x = x.max(1).values
    x[nv_frames:] = 0
    return x


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def select_tokens(maps_list, ts, nv_frames, diffuse=DIFFUSE):
    """Decide on the probes which tokens each copy uses (for the whole trajectory); writes ts["keep"] = {branch:
    set(positions)} and returns per-token diagnostics.
    (1) diffuse: tokens whose probe-mean raw curve has q10 / q99 > diffuse are dropped;
    (2) anti-correlated: tokens whose curve correlates negatively (over the valid frames) with the source subject
        words (mean of the normalized curves of the subject tokens that pass (1)) are dropped. The reference is the
        model's own attention, not the signal energy. Without a usable subject token only (1) applies."""
    keep, diag = {}, {}
    raw = {}
    for br in ("src", "tar"):
        u = _positions(ts, br)
        ms = [m.get(br) for m in maps_list if m.get(br) is not None]
        if not u or not ms:
            continue
        raw[br] = (u, torch.stack(ms).mean(0)[:nv_frames].float())
    ref = None
    if "src" in raw:
        u, m = raw["src"]
        sub = [j for j, p in enumerate(u) if p in ts["src"]["subj"]]
        cs = []
        for j in sub:
            c = m[:, j]
            if float(c.quantile(0.1) / c.quantile(0.99).clamp_min(1e-12)) <= diffuse:
                cs.append(c / c.quantile(0.99).clamp_min(1e-12))
        ref = torch.stack(cs).mean(0) if cs else None
    for br, (u, m) in raw.items():
        keep[br] = set()
        for j, p in enumerate(u):
            c = m[:, j]
            con = float(c.quantile(0.1) / c.quantile(0.99).clamp_min(1e-12))
            r = _corr(c, ref) if ref is not None else None
            ok = con <= diffuse and (r is None or r > 0)
            if ok:
                keep[br].add(p)
            diag[f"{br}:{ts['pieces'][br][p]}@{p}"] = dict(con=round(con, 2), r=None if r is None else round(r, 2), keep=ok)
    ts["keep"] = keep
    return diag


def otsu(x, bins=64):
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


def smooth(x, k=SMOOTH):
    return F.avg_pool1d(x[None, None].float(), k, 1, k // 2, count_include_pad=False)[0, 0]


def binarize(x, nv_frames, tau=TAU):
    s = smooth(x)
    thr = max(otsu(s[:nv_frames]), tau)
    b = s > thr
    b[nv_frames:] = False
    return b


def dilate(b, r):
    return (F.max_pool1d(b[None, None].float(), 2 * r + 1, 1, r)[0, 0] > 0) if r > 0 else b


def soft(b, dil=M_DIL, blur=M_BLUR):
    m = dilate(b.bool(), dil).float()
    if blur > 0:
        r = max(1, int(round(3 * blur)))
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / blur) ** 2)
        k = (k / k.sum()).to(m.device)
        m = F.conv1d(F.pad(m[None, None], (r, r), mode="replicate"), k.view(1, 1, -1))[0, 0]
    return m.clamp(0, 1)


def as_mask(x, device):
    """(N,) -> (1, N, 1) float."""
    return x.float().to(device).view(1, -1, 1)
