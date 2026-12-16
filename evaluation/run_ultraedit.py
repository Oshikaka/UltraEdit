#!/usr/bin/env python
"""Run the UltraEdit image editor (FLUX.1-dev) on SPRITE or PIE-Bench.

    python evaluation/run_ultraedit.py --benchmark sprite --out runs/sprite
    python evaluation/run_ultraedit.py --benchmark pie --data PIE-Bench_v1 --out runs/pie
    # several GPUs: one process per GPU, each with its own shard
    CUDA_VISIBLE_DEVICES=1 python evaluation/run_ultraedit.py --benchmark sprite --out runs/sprite \
        --shard 1 --num-shards 8

Each edit is run from the source image, the two prompts and the subject phrase, at the benchmark's protocol seed
(SPRITE 0, PIE-Bench 42) unless --seeds is given. Results: <out>/<edit id>/seed<k>.png and seed<k>.json. Finished
outputs are skipped, so a run can be stopped and resumed (--overwrite makes them again). Relative paths are relative to
the current directory.
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
import ultraedit as ue  # noqa: E402  (sets the deterministic BLAS workspace before torch is imported)
from evaluation.benchmarks import add_selection_args, check_selection, output_path, seeds_of  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_args(ap)
    ap.add_argument("--out", required=True, help="output folder of this run")
    ap.add_argument("--overwrite", action="store_true", help="make the outputs again even if they exist")
    ap.add_argument("--model-id", "--model_id", dest="model_id", default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--device", default="cuda")
    return ap, ap.parse_args(argv)


def main(argv=None):
    ap, args = parse_args(argv)
    edits = check_selection(ap, args)
    for e in edits:
        if not os.path.isfile(e["image"]):
            ap.error(f"{e['id']}: source image not found: {e['image']}")
    jobs = [(e, s) for e in edits for s in seeds_of(e, args.seeds)
            if args.overwrite or not os.path.exists(output_path(args.out, e, s))]
    print(f"{args.benchmark}: {len(edits)} edits selected, {len(jobs)} outputs to make -> {args.out}", flush=True)
    if not jobs:
        return

    ed = ue.load_editor(args.model_id, device=args.device)
    src_cache = {}   # the prepared source of the last image (edits of one image share it)
    for i, (e, seed) in enumerate(jobs):
        if e["image"] not in src_cache:
            src_cache = {e["image"]: ue.prepare_source(ed, e["image"])}
        case = dict(name=e["id"], source_prompt=e["source_prompt"], target_prompt=e["target_prompt"],
                    subject=e["subject"])
        res = ue.edit(ed, case, seed=seed, src=src_cache[e["image"]])
        path = output_path(args.out, e, seed)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
            json.dump(dict(res.info, benchmark=args.benchmark, source_prompt=e["source_prompt"],
                           target_prompt=e["target_prompt"], subject=e["subject"]), f, indent=1, default=str)
        res.image.save(path + ".tmp.png")   # the PNG last: an edit counts as done only once its PNG exists
        os.replace(path + ".tmp.png", path)
        print(f"[{time.strftime('%H:%M:%S')}] {i + 1}/{len(jobs)} {e['id']} seed {seed}: NFE {res.info.get('nfe')}, "
              f"{res.info.get('secs')} s", flush=True)
    print(f"done: {len(jobs)} outputs -> {args.out}")


if __name__ == "__main__":
    main()
