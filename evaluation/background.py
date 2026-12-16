#!/usr/bin/env python
"""Background preservation: PSNR between the output and the source image outside the edited part.

    python evaluation/background.py --benchmark sprite --run runs/sprite
    python evaluation/background.py --benchmark pie --data PIE-Bench_v1 --run runs/pie

SPRITE: the edited part is the union of the CLIPSeg masks of the subject phrase on the source and on the output
(probability > 0.5 x its maximum), dilated by 16 pixels; PSNR (0-255) on the pixels outside it.
PIE-Bench: as in the PIE-Bench evaluation code, both images are multiplied by (1 - edit mask) and the PSNR (range 1)
is taken over the whole image; edits whose mask covers the whole image (no unedited part) get NaN.

Results: <run>/background.csv, one row per (edit, seed): id, seed, bg_psnr, bg_fraction; shard files and resuming as
in qwen_judge.py (rows already in the files are kept and not computed again).
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
from evaluation.benchmarks import add_selection_args, check_selection, output_path, pie_mask, seeds_of  # noqa: E402
from evaluation.results import read_csv, shard_path, write_csv  # noqa: E402

CLIPSEG = "CIDAS/clipseg-rd64-refined"
CLIPSEG_REVISION = "999e0328d9e10b484360c477313983f9afdd7050"
SUBJECT_DILATION = 16   # pixels


class SubjectSegmenter:
    """CLIPSeg mask of a text phrase."""

    def __init__(self, device):
        import torch
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        self.torch, self.device = torch, device
        self.model = CLIPSegForImageSegmentation.from_pretrained(CLIPSEG, revision=CLIPSEG_REVISION).to(device).eval()
        self.proc = CLIPSegProcessor.from_pretrained(CLIPSEG, revision=CLIPSEG_REVISION)

    def mask(self, img, text, rel_thr=0.5):
        """(h, w) bool tensor: probability > rel_thr x its maximum."""
        import torch.nn.functional as F
        with self.torch.no_grad():
            inp = self.proc(text=[text], images=[img], return_tensors="pt").to(self.device)
            # the processor resizes to 352 px, the model's default input is 224 px
            logits = self.model(**inp, interpolate_pos_encoding=True).logits.float()
            prob = self.torch.sigmoid(logits).reshape(1, 1, *logits.shape[-2:])
            p = F.interpolate(prob, size=(img.height, img.width), mode="bilinear", align_corners=False)[0, 0]
        return p > rel_thr * p.max()


def dilate(m, r):
    import torch.nn.functional as F
    return F.max_pool2d(m.float()[None, None], 2 * r + 1, 1, r)[0, 0] > 0


def sprite_background(seg, edit, output, cache):
    """-> (bg_psnr, bg_fraction) outside the dilated union of the subject masks of source and output."""
    key = (edit["image"], edit["subject"])   # edits of one image can name different subjects
    if key not in cache:
        s = Image.open(edit["image"]).convert("RGB")
        cache.clear()
        cache[key] = (np.asarray(s, np.float32), seg.mask(s, edit["subject"]))
    a0, m_src = cache[key]
    img = Image.open(output).convert("RGB").resize((a0.shape[1], a0.shape[0]))
    m_out = seg.mask(img, edit["subject"])
    bg = ~dilate(m_out | m_src, SUBJECT_DILATION).cpu().numpy()
    d = np.abs(np.asarray(img, np.float32) - a0)[bg]
    mse = float((d ** 2).mean()) if d.size else float("nan")
    psnr = 10 * np.log10(255 ** 2 / mse) if d.size and mse > 0 else float("nan")
    return float(psnr), float(bg.mean())


def pie_background(edit, output):
    """-> (PSNR of the unedited part, its fraction of the image)."""
    src = Image.open(edit["image"]).convert("RGB")
    out = Image.open(output).convert("RGB")
    if out.size != src.size:
        out = out.resize(src.size, Image.BICUBIC)
    keep = (1 - pie_mask(edit["mask"]))[:, :, None].repeat(3, 2).astype(np.float32)
    if keep.sum() == 0:
        return float("nan"), 0.0
    a = np.asarray(out, np.float32) / 255 * keep
    b = np.asarray(src, np.float32) / 255 * keep
    mse = float(np.mean((a.astype(np.float64) - b) ** 2))
    return float(10 * np.log10(1.0 / mse)) if mse > 0 else float("inf"), float(keep[..., 0].mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_args(ap)
    ap.add_argument("--run", required=True, help="folder of the outputs (<run>/<edit id>/seed<k>.png)")
    ap.add_argument("--out", default=None, help="result CSV (default: <run>/background.csv; a shard suffix is added "
                    "with --num-shards > 1)")
    ap.add_argument("--device", default=None, help="CLIPSeg device for SPRITE (default: cuda if available)")
    args = ap.parse_args(argv)
    edits = check_selection(ap, args)
    base = args.out or os.path.join(args.run, "background.csv")
    out = shard_path(base, args.shard, args.num_shards)
    jobs = [(e, s) for e in edits for s in seeds_of(e, args.seeds)]
    missing = [f"{e['id']} seed {s}" for e, s in jobs if not os.path.isfile(output_path(args.run, e, s))]
    if missing:
        ap.error(f"{len(missing)} of {len(jobs)} outputs missing in {args.run}, e.g. {missing[:3]}")
    done = set(read_csv(base))
    rows = read_csv(out, all_shards=False)
    todo = [(e, s) for e, s in jobs if (e["id"], s) not in done]
    print(f"{args.benchmark}: {len(jobs)} outputs selected, {len(todo)} to compute -> {out}", flush=True)
    if not todo:
        return

    seg = None
    if args.benchmark == "sprite":
        import torch
        seg = SubjectSegmenter(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cache = {}
    for e, seed in todo:
        output = output_path(args.run, e, seed)
        psnr, frac = sprite_background(seg, e, output, cache) if seg else pie_background(e, output)
        rows[(e["id"], seed)] = dict(id=e["id"], seed=seed, bg_psnr=psnr, bg_fraction=frac)
    write_csv(out, rows, ["id", "seed", "bg_psnr", "bg_fraction"])
    print(f"{len(todo)} outputs -> {out}")


if __name__ == "__main__":
    main()
