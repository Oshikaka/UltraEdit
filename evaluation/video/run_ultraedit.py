#!/usr/bin/env python
"""Run the UltraEdit video editor (Wan2.1-T2V-1.3B) on FiVE-Bench, NRVBench or the IVEBench motion subset.

    python evaluation/video/run_ultraedit.py --benchmark five --download --out runs/five
    python evaluation/video/run_ultraedit.py --benchmark ivebench --out runs/ivebench          # seeds 0, 1, 2
    # several GPUs: one process per GPU, each with its own shard (shards split by source clip)
    CUDA_VISIBLE_DEVICES=1 python evaluation/video/run_ultraedit.py --benchmark nrvbench --out runs/nrvbench \
        --shard 1 --num-shards 8

Every edit runs at the editor's paper settings (832 x 480, 16 steps, CFG 5, scaling back once) from the converted source
clip, the two prompts and the subject phrases, at the benchmark's protocol seeds (FiVE-Bench and NRVBench 0, IVEBench
0, 1 and 2) unless --seeds is given. Results: <out>/<edit id>/seed<k>.mp4 (H.264, 16 fps; the metrics read this file),
seed<k>.json (settings, timing, SHA-256 of the uint8 frames) and, with --save-npy, seed<k>.npy (exact frames).
Finished outputs (their .json exists) are skipped, so a run can be stopped and resumed; --overwrite reruns them.
Relative paths are relative to the current directory.
"""
import argparse
import hashlib
import json
import os
import sys
import time

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, REPO)
from evaluation.video.benchmarks import (add_selection_args, check_selection, output_path,  # noqa: E402
                                         source_available, source_frames)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    add_selection_args(ap)
    ap.add_argument("--out", required=True, help="output folder of this run")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the benchmark's protocol seeds")
    ap.add_argument("--save-npy", "--save_npy", dest="save_npy", action="store_true",
                    help="also save the exact uint8 frames (seed<k>.npy, about 50 MB per edit)")
    ap.add_argument("--overwrite", action="store_true", help="rerun finished outputs")
    ap.add_argument("--device", default="cuda")
    return ap, ap.parse_args(argv)


def main(argv=None):
    ap, args = parse_args(argv)
    edits = check_selection(ap, args)
    if args.seeds is not None and any(s < 0 for s in args.seeds):
        ap.error("--seeds must be non-negative")
    out = os.path.abspath(args.out)
    todo = [(e, s) for e in edits for s in (args.seeds if args.seeds is not None else e["seeds"])
            if args.overwrite or not os.path.exists(output_path(out, e, s, "json"))]
    print(f"{args.benchmark}: {len(edits)} edits selected, {len(todo)} outputs to make -> {out}", flush=True)
    if not todo:
        return
    absent = sorted({e["clip"] for e, _ in todo if not source_available(e, args.data)})
    if absent:
        ap.error(f"{len(absent)} source clips are missing (e.g. {absent[:3]}): download the benchmark (--download) "
                 f"or pass --data")
    import numpy as np
    from ultraedit.video import edit_video, load_editor, write_mp4

    t0 = time.time()
    ed = load_editor(device=args.device)
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)
    latent_of = {}
    for i, (e, seed) in enumerate(todo):
        frames = source_frames(e, args.data)
        if e["clip"] not in latent_of:                 # encode each source clip once
            latent_of.clear()
            latent_of[e["clip"]] = ed.encode_video(frames)
        t1 = time.time()
        res = edit_video(ed, frames, e["source_prompt"], e["target_prompt"], e["subject"], e["subject_target"],
                         seed=seed, scale_back="once", latent=latent_of[e["clip"]])
        p = output_path(out, e, seed)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        write_mp4(p, res.frames, fps=16)
        if args.save_npy:
            np.save(output_path(out, e, seed, "npy"), res.frames)
        meta = dict(benchmark=e["benchmark"], id=e["id"], clip=e["clip"], category=e["category"], seed=seed,
                    source_prompt=e["source_prompt"], target_prompt=e["target_prompt"], subject=e["subject"],
                    subject_target=e["subject_target"], frames=list(res.frames.shape),
                    frames_sha256=hashlib.sha256(np.ascontiguousarray(res.frames).tobytes()).hexdigest(),
                    seconds=round(time.time() - t1, 1))
        meta.update({k: v for k, v in res.info.items() if k not in meta})
        with open(output_path(out, e, seed, "json"), "w", encoding="utf-8") as f:      # written last: marks the output as finished
            json.dump(meta, f, indent=1)
        print(f"[{i + 1}/{len(todo)}] {e['id']} seed {seed}: {meta['seconds']} s", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
