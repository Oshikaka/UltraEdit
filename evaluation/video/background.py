#!/usr/bin/env python
"""Background preservation (BG) of a run: PSNR to the source outside the edited subject, with tracked subject masks.

    python evaluation/video/background.py --benchmark ivebench --run runs/ivebench --seeds 0 1 2 --out results/ivebench_bg.csv
    python evaluation/video/background.py --benchmark five --data video_benchmarks --run runs/five --out results/five_bg.csv \
        --shard 0 --num-shards 8
    python evaluation/video/background.py --benchmark five --merge results/five_bg_s*.csv --out results/five_bg.csv

Masks (one SAM 2 track per object, prompted with Grounding DINO boxes):
  source   the benchmark's own subject masks (FiVE-Bench, NRVBench); IVEBench: the subject phrase tracked in the source;
  output   by edit type: remove -> none; color / material -> the source subject phrase without the changed attribute
           words; add -> the subject and the added object (words the target prompt adds); swap, motion and the NRVBench
           categories -> the target subject phrase (the source phrase if it is never detected).
  Tracking: Grounding DINO (grounding-dino-base, box threshold 0.30, text threshold 0.25) on every 4th frame and the last
  frame; the best-scoring frame's best box prompts SAM 2.1 (hiera-large), propagated forward and backward; up to three
  rounds re-prompt frames where a confident (>= 0.35), not much smaller box disagrees with the mask (IoU < 0.3).
BG: the excluded region is the union of the source and output masks (remove: source only; add: output only), dilated by
16 px (elliptic kernel) frame by frame; PSNR pools the squared error of all background pixels of the clip (RGB, 0-255).
The paper's table reports BG gated by edit success (a failed edit scores 0): see summarize.py.
Masks are cached in <work>/masks/ (--work, default: next to --out). Outputs are read from <run>/<id>/seed<k>.mp4.
Every row and cached mask records the SHA-256 of its output file: an existing --out file is extended (rows of other
edits are kept), and a row or mask is reused only if the output file is unchanged.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, REPO)
from evaluation.video import benchmarks as B  # noqa: E402
from evaluation.video import pins  # noqa: E402

BOX_T, TEXT_T, REDET_T = 0.30, 0.25, 0.35
DILATE = 16
GDINO = "IDEA-Research/grounding-dino-base"
SAM2 = "facebook/sam2.1-hiera-large"
REMOVE, ADD, ATTRIBUTE = {"remove"}, {"add"}, {"color", "material"}
STOP = {"a", "an", "the", "and", "with", "of", "on", "in", "its", "his", "her", "their", "while", "is", "to", "at"}


# ------------------------------------------------------------------ video reading and prompt words
def read_video(path, n=None):
    """uint8 (F, H, W, 3) frames of an mp4 (imageio-ffmpeg decoding), cut to the first n frames."""
    import imageio.v2 as imageio
    r = imageio.get_reader(path)
    v = np.stack([np.asarray(f)[..., :3] for f in r])
    r.close()
    return v[:n] if n else v


def write_mp4(path, frames, fps=16):
    """H.264 MP4 with the settings of the editor's outputs (ultraedit.video.write_mp4)."""
    import imageio.v2 as imageio
    imageio.mimwrite(path, list(frames), fps=fps, codec="libx264", quality=8, macro_block_size=8)


def _strip_brackets(s):
    return (s or "").replace("[", "").replace("]", "").strip()


def prompt_diff(src, tgt):
    """Word-level differences of two prompts: [(source words, target words), ...]."""
    import difflib
    a, b = _strip_brackets(src).rstrip(".").split(), _strip_brackets(tgt).rstrip(".").split()
    return [(" ".join(a[i1:i2]), " ".join(b[j1:j2]))
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes() if op != "equal"]


def added_phrase(edit):
    """Content words that the target prompt adds (the object of an add edit)."""
    words = []
    for _, t in prompt_diff(edit["source_prompt"], edit["target_prompt"]):
        words += [w for w in t.lower().replace(",", "").split() if w not in STOP and not w.endswith("ing")]
    return " ".join(words) or None


def edit_phrases(edit):
    """Objects to track in the output, each a list of alternative phrases (the first one detected is used)."""
    t, subj, subj_t = edit["category"], edit["subject"], edit["subject_target"]
    if t in REMOVE:
        return []
    if t in ATTRIBUTE:
        gone = {w.lower().strip(",.") for a, _ in prompt_diff(edit["source_prompt"], edit["target_prompt"]) for w in a.split()}
        bare = " ".join(w for w in subj.split() if w.lower().strip(",.") not in gone)
        return [[bare, subj, subj_t]]
    if t in ADD:
        return [[subj], [added_phrase(edit) or subj_t, subj_t]]
    return [[subj_t, subj]]


def clean(ph):
    """Drop a leading article and the final period, lower case ("A jeep." -> "jeep")."""
    return re.sub(r"^(a|an|the)\s+", "", (ph or "").strip().rstrip("."), flags=re.I).lower()


# ------------------------------------------------------------------ Grounding DINO + SAM 2 tracking
class Tracker:
    def __init__(self, device="cuda"):
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2VideoModel,
                                  Sam2VideoProcessor)
        self.torch, self.dev = torch, device
        rg, rs = pins.revision(GDINO), pins.revision(SAM2)
        self.gp = AutoProcessor.from_pretrained(GDINO, revision=rg)
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO, revision=rg).to(device).eval()
        self.sp = Sam2VideoProcessor.from_pretrained(SAM2, revision=rs)
        self.sam = Sam2VideoModel.from_pretrained(SAM2, revision=rs).to(device).eval()

    def detect(self, frame, phrase):
        """[(box [x0, y0, x1, y1], score), ...] with score >= 0.30, best first."""
        from PIL import Image
        torch = self.torch
        with torch.no_grad():
            text = phrase.lower().strip().rstrip(".") + "."
            inp = self.gp(images=Image.fromarray(frame), text=text, return_tensors="pt").to(self.dev)
            out = self.gd(**inp)
            r = self.gp.post_process_grounded_object_detection(out, inp["input_ids"], threshold=BOX_T,
                                                               text_threshold=TEXT_T, target_sizes=[frame.shape[:2]])[0]
        order = torch.argsort(r["scores"], descending=True)
        return [([float(v) for v in r["boxes"][i]], float(r["scores"][i])) for i in order]

    def propagate(self, frames, prompts):
        """prompts: {frame index: box} of one object. Returns bool (F, H, W)."""
        torch = self.torch
        F, H, W = frames.shape[:3]
        out = np.zeros((F, H, W), bool)
        with torch.no_grad():
            sess = self.sp.init_video_session(video=list(frames), inference_device=self.dev, dtype=torch.float32)
            for fi, box in sorted(prompts.items()):
                self.sp.add_inputs_to_inference_session(inference_session=sess, frame_idx=fi, obj_ids=1,
                                                        input_boxes=[[box]])
                self.sam(inference_session=sess, frame_idx=fi)
            first = min(prompts)

            def run(reverse):
                for o in self.sam.propagate_in_video_iterator(sess, start_frame_idx=first, reverse=reverse):
                    m = self.sp.post_process_masks([o.pred_masks], original_sizes=[[H, W]], binarize=True)[0]
                    out[o.frame_idx] = m[0, 0].cpu().numpy() > 0
            run(False)
            if first > 0:
                run(True)
        return out

    def track_phrase(self, frames, phrase, step=4, rounds=3):
        keys = sorted(set(list(range(0, len(frames), step)) + [len(frames) - 1]))
        dets = {k: self.detect(frames[k], phrase) for k in keys}
        top = {k: (d[0][1] if d else 0.0) for k, d in dets.items()}
        anchor = max(top, key=top.get)
        info = dict(phrase=phrase, det_score=round(top[anchor], 3), anchor=anchor, redetect=[])
        if not dets[anchor]:
            return np.zeros(frames.shape[:3], bool), info
        abox = dets[anchor][0][0]
        prompts = {anchor: abox}
        m = self.propagate(frames, prompts)
        for _ in range(rounds):
            lost = {}
            for k, d in dets.items():
                if k in prompts:
                    continue
                # only boxes about as large as the anchor box: a box of the head alone would shrink the track
                cand = [(b, sc) for b, sc in d if sc >= REDET_T and _area(b) >= 0.5 * _area(abox)]
                if not cand:
                    continue
                box = cand[0][0]
                mb = _mask_box(m[k])
                if mb is None or _box_iou(mb, box) < 0.3:
                    lost[k] = box
            if not lost:
                break
            prompts.update(lost)
            info["redetect"] += sorted(lost)
            m = self.propagate(frames, prompts)
        return m, info

    def track(self, frames, objects):
        """objects: [[phrase, fallback phrase, ...], ...]; returns the union mask and one info dict per object."""
        out = np.zeros(frames.shape[:3], bool)
        infos = []
        for alts in objects:
            alts = [clean(x) for x in alts if x]
            alts = [x for i, x in enumerate(alts) if x and x not in alts[:i]]
            if not alts:
                continue
            for ph in alts:
                m, info = self.track_phrase(frames, ph)
                if info["det_score"] > 0:
                    break
            out |= m
            infos.append(info)
        return out, infos


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-6)


def _mask_box(m):
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def _save_mask(p, m, info):
    import tempfile
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".npz", dir=os.path.dirname(p))
    os.close(fd)
    np.savez_compressed(tmp, bits=np.packbits(m), shape=np.array(m.shape), info=json.dumps(info))
    os.replace(tmp, p)


def _load_mask(p):
    z = np.load(p)
    sh = tuple(z["shape"])
    return np.unpackbits(z["bits"])[:int(np.prod(sh))].reshape(sh).astype(bool), json.loads(str(z["info"]))


def source_mask(tracker, edit, frames, data, work):
    gt = B.source_mask(edit, len(frames), data)
    if gt is not None:
        return gt, dict(source="benchmark mask")
    p = os.path.join(work, "masks", edit["benchmark"], "_source", edit["clip"] + ".npz")
    if os.path.exists(p):
        return _load_mask(p)
    m, infos = tracker.track(frames, [[edit["subject"]]])
    info = dict(source="track", tracks=infos)
    _save_mask(p, m, info)
    return m, info


def output_mask(tracker, edit, seed, video, work, output_sha256):
    """Tracked subject mask of an output; the cache is used only if it was made from the same output file."""
    p = os.path.join(work, "masks", edit["benchmark"], edit["id"], f"seed{seed}.npz")
    if os.path.exists(p):
        m, info = _load_mask(p)
        if info.get("output_sha256") == output_sha256:
            return m, info
    ph = edit_phrases(edit)
    if not ph:
        m, info = np.zeros(video.shape[:3], bool), dict(source="none (remove)")
    else:
        m, infos = tracker.track(video, ph)
        info = dict(source="track", tracks=infos)
    info["output_sha256"] = output_sha256
    _save_mask(p, m, info)
    return m, info


# ------------------------------------------------------------------ BG metric
def dilate(m, r=DILATE):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return np.stack([cv2.dilate(x.astype(np.uint8), k) > 0 for x in m])


def psnr(a, b, mask):
    d = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    d = d[mask]
    return float(10 * np.log10(255 ** 2 / max(float(d.mean()), 1e-8))) if d.size else np.nan


def background_psnr(src, src_mask, out, out_mask, category):
    """PSNR outside the dilated excluded region (remove: source mask; add: output mask; otherwise their union)."""
    n = min(len(src), len(out))
    s, ms, v, mo = src[:n], src_mask[:n], out[:n], out_mask[:n]
    excl = ms if category in REMOVE else (mo if category in ADD else (ms | mo))
    bg = ~dilate(excl)
    return psnr(v, s, bg), float(bg.mean())


# ------------------------------------------------------------------ CLI
def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    B.add_selection_args(ap)
    ap.add_argument("--run", help="run folder (<run>/<id>/seed<k>.mp4)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the benchmark's protocol seeds")
    ap.add_argument("--out", required=True, help="per-edit CSV to write")
    ap.add_argument("--work", default=None, help="mask cache folder (default: <out without .csv>_work)")
    ap.add_argument("--merge", nargs="+", metavar="CSV", help="only merge these shard CSVs into --out")
    ap.add_argument("--device", default="cuda")
    ap._option_string_actions["--benchmark"].required = False      # not needed for --merge
    a = ap.parse_args(argv)
    if a.merge:
        missing = [f for f in a.merge if not os.path.exists(f)]
        if missing:
            ap.error(f"not found: {missing}")
        rows = []
        for f in a.merge:
            with open(f, encoding="utf-8", newline="") as fh:
                rows += list(csv.DictReader(fh))
        write_csv(a.out, rows)
        print(f"merged {len(rows)} rows -> {a.out}")
        return
    if not a.benchmark:
        ap.error("--benchmark is required (except with --merge)")
    if not a.run or not os.path.isdir(a.run):
        ap.error(f"--run folder not found: {a.run}")
    edits = B.check_selection(ap, a)
    todo = [(e, s) for e in edits for s in (a.seeds if a.seeds is not None else e["seeds"])]
    missing = [f"{e['id']}/seed{s}" for e, s in todo if not os.path.exists(B.output_path(a.run, e, s))]
    if missing:
        ap.error(f"{len(missing)} outputs missing in {a.run}, e.g. {missing[:3]}")
    work = a.work or os.path.splitext(os.path.abspath(a.out))[0] + "_work"
    if not todo:
        print("no edits selected; nothing to do")
        return
    sha = {(e["id"], s): pins.sha256_file(B.output_path(a.run, e, s)) for e, s in todo}
    old = {}
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8", newline="") as f:
            old = {(r["benchmark"], r["id"], r["seed"]): r for r in csv.DictReader(f)}
    keep = {k: r for k, r in old.items()
            if not (k[0] == a.benchmark and (k[1], int(k[2])) in sha and r.get("output_sha256") == sha[(k[1], int(k[2]))])}
    reuse = {k: r for k, r in old.items() if k not in keep}
    todo = [(e, s) for e, s in todo if (e["benchmark"], e["id"], str(s)) not in reuse]
    print(f"{len(todo)} outputs to measure, {len(reuse)} unchanged in {a.out}", flush=True)
    rows, srcs = list(reuse.values()), {}
    if todo:
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        tracker = Tracker(a.device)
    for e, s in todo:
        t0 = time.time()
        if e["clip"] not in srcs:
            srcs.clear()
            fr = B.source_frames(e, a.data)
            srcs[e["clip"]] = (fr, source_mask(tracker, e, fr, a.data, work)[0])
        src, ms = srcs[e["clip"]]
        v = read_video(B.output_path(a.run, e, s), len(src))
        mo, info = output_mask(tracker, e, s, v, work, sha[(e["id"], s)])
        bg, frac = background_psnr(src, ms, v, mo, e["category"])
        det = min([t["det_score"] for t in info.get("tracks", [])] or [np.nan])
        rows.append(dict(benchmark=e["benchmark"], id=e["id"], category=e["category"], seed=s, bg_psnr=round(bg, 3),
                         bg_frac=round(frac, 4), src_mask_frac=round(float(ms.mean()), 4),
                         out_mask_frac=round(float(mo.mean()), 4), out_det_score=det,
                         output_sha256=sha[(e["id"], s)]))
        print(f"{e['id']} seed {s}: BG {bg:.2f} dB ({time.time() - t0:.1f} s)", flush=True)
    done = {(r["benchmark"], r["id"], str(r["seed"])) for r in rows}
    rows += [r for k, r in keep.items() if k not in done]          # rows of other edits / benchmarks stay
    order = {e["id"]: i for i, e in enumerate(B.load(a.benchmark, a.data))}
    rows.sort(key=lambda r: (r["benchmark"], order.get(r["id"], len(order)), str(r["seed"])))
    write_csv(a.out, rows)
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
