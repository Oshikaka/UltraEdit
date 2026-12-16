"""Forced alignment (CTC Viterbi with wav2vec2-base-960h), the word-level difference of the source and target
transcripts, and the source time span of each edit.

F5-TTS concatenates the text to the input frame by frame and has no text -> audio cross-attention, so the region
cannot be read from attention maps; forced alignment gives each word's time span instead.

A word without letters (a number such as "20", or a symbol) has no CTC label: it gets the gap between its aligned
neighbors. Writing numbers as words ("twenty") gives tighter spans.

Word-level difference: transcripts are split into word and punctuation tokens (so "." -> "?" or an added comma also
counts as an edit) and aligned with difflib. Every edit operation gives one span on the source:
  * replace / delete: the span of the replaced / deleted source words (a punctuation token spans the gap between
    its neighboring words);
  * insert: the gap between the two words around the insertion point (at least INS_MIN seconds, centered).
"""
import difflib
import re

import numpy as np
import torch

W2V = "facebook/wav2vec2-base-960h"
ASR_SR = 16000
INS_MIN = 0.12

PUNCT = set(".,?!;:")


def tokens(text):
    """'Hello, world.' -> ['hello', ',', 'world', '.'] (lower case, quotes removed, apostrophes kept)."""
    t = text.replace("’", "'").replace("“", '"').replace("”", '"').replace("—", " , ").replace("-", " ")
    out = []
    for m in re.finditer(r"[A-Za-z0-9']+|[.,?!;:]", t):
        w = m.group(0).lower().strip("'")
        if w:
            out.append(w)
    return out


def words_only(text):
    return [w for w in tokens(text) if w not in PUNCT]


class Aligner:
    def __init__(self, device="cuda"):
        from .f5 import install_rocm_sdpa_fix
        install_rocm_sdpa_fix()                # wav2vec2 uses SDPA too (see f5.py)
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.proc = Wav2Vec2Processor.from_pretrained(W2V)
        self.model = Wav2Vec2ForCTC.from_pretrained(W2V).to(device).eval()
        self.device = device
        self.vocab = self.proc.tokenizer.get_vocab()
        self.blank = self.proc.tokenizer.pad_token_id

    @torch.no_grad()
    def emissions(self, wav16):
        x = self.proc(wav16, sampling_rate=ASR_SR, return_tensors="pt").input_values.to(self.device)
        lp = self.model(x).logits.log_softmax(-1)[0].float().cpu().numpy()       # (T, V), 20 ms per frame
        return lp, len(wav16) / ASR_SR / lp.shape[0]

    def align(self, wav16, text):
        """[(word, start s, end s)] in the order of words_only(text). CTC Viterbi (standard trellis over letters and
        the '|' word boundary); words without letters get the gap between their aligned neighbors."""
        words = words_only(text)
        lp, dt = self.emissions(wav16)
        seq, wid = [], []
        for k, w in enumerate(words):
            for ch in w.upper():
                if ch in self.vocab:
                    seq.append(self.vocab[ch])
                    wid.append(k)
            if k < len(words) - 1:
                seq.append(self.vocab["|"])
                wid.append(-1)
        T = lp.shape[0]
        ext = [self.blank]                     # blank, y1, blank, y2, ..., blank
        for y in seq:
            ext += [y, self.blank]
        L = len(ext)
        NEG = -1e30
        dp = np.full((T, L), NEG)
        bp = np.zeros((T, L), np.int64)
        dp[0, 0] = lp[0, ext[0]]
        if L > 1:
            dp[0, 1] = lp[0, ext[1]]
        ok2 = np.array([j >= 2 and ext[j] != self.blank and ext[j] != ext[j - 2] for j in range(L)])
        for t in range(1, T):
            prev = dp[t - 1]
            c0 = prev
            c1 = np.concatenate([[NEG], prev[:-1]])
            c2 = np.concatenate([[NEG, NEG], prev[:-2]])
            c2 = np.where(ok2, c2, NEG)
            stack = np.stack([c0, c1, c2])
            arg = stack.argmax(0)
            dp[t] = stack.max(0) + lp[t, ext]
            bp[t] = arg
        j = L - 1 if dp[T - 1, L - 1] >= dp[T - 1, L - 2] else L - 2
        path = []
        for t in range(T - 1, -1, -1):
            path.append((t, j))
            j -= bp[t, j]
        path.reverse()
        span = {}
        for t, j in path:
            if j % 2 == 1:                       # non-blank position of ext -> index (j - 1) / 2 of seq
                k = wid[(j - 1) // 2]
                if k >= 0:
                    a, b = span.get(k, (t, t))
                    span[k] = (min(a, t), max(b, t))
        out = [(w, span[k][0] * dt, (span[k][1] + 1) * dt) if k in span else (w, None, None)
               for k, w in enumerate(words)]
        return _fill_unaligned(out, T * dt)


def _fill_unaligned(out, total):
    """Words without a span (no letters, hence no CTC label) get the gap between their aligned neighbors."""
    res = list(out)
    for k, (w, a, b) in enumerate(res):
        if a is None:
            prev = next((res[j][2] for j in range(k - 1, -1, -1) if res[j][2] is not None), 0.0)
            nxt = next((out[j][1] for j in range(k + 1, len(out)) if out[j][1] is not None), total)
            res[k] = (w, prev, max(nxt, prev))
    return res


def to16k(wav24):
    import soxr
    return soxr.resample(np.asarray(wav24, np.float32), 24000, ASR_SR, quality="HQ").astype(np.float32)


# ------------------------------------------------------------------------------------------- word-level difference

def token_spans(text, word_al):
    """Source span of every token: words = aligned span; punctuation = end of the previous word to start of the
    next one."""
    toks = tokens(text)
    spans, wi = [], 0
    for tk in toks:
        if tk in PUNCT:
            prev_end = word_al[wi - 1][2] if wi > 0 else 0.0
            nxt = word_al[wi][1] if wi < len(word_al) else prev_end
            spans.append((tk, prev_end, max(nxt, prev_end)))
        else:
            spans.append((tk, word_al[wi][1], word_al[wi][2]))
            wi += 1
    return toks, spans


def edit_ops(src_text, tar_text, word_al):
    """difflib alignment of source / target tokens -> [dict(op, src, tar, t0, t1)] (span on the source, seconds)."""
    st, spans = token_spans(src_text, word_al)
    tt = tokens(tar_text)
    ops = []
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, st, tt, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op in ("replace", "delete"):
            t0, t1 = spans[i0][1], spans[i1 - 1][2]
            if all(x in PUNCT for x in st[i0:i1]):      # punctuation only ("." -> "?"): extend to the previous word
                prev = [sp for sp in spans[:i0] if sp[0] not in PUNCT]
                if prev:
                    t0 = prev[-1][1]
        else:                                  # insert before source token i0
            a = spans[i0 - 1][2] if i0 > 0 else (spans[0][1] if spans else 0.0)
            b = spans[i0][1] if i0 < len(spans) else a
            t0, t1 = min(a, b), max(a, b)
            if t1 - t0 < INS_MIN:
                c = 0.5 * (t0 + t1)
                t0, t1 = c - INS_MIN / 2, c + INS_MIN / 2
            if all(x in PUNCT for x in tt[j0:j1]):      # inserted punctuation only (a pause): extend to the previous word
                prev = [sp for sp in spans[:i0] if sp[0] not in PUNCT]
                if prev:
                    t0 = min(t0, prev[-1][1])
        ops.append(dict(op=op, src=st[i0:i1], tar=tt[j0:j1], t0=round(float(t0), 3), t1=round(float(t1), 3)))
    return ops
