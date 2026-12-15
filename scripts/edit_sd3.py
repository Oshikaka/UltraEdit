#!/usr/bin/env python
"""Edit images with UltraEdit on Stable Diffusion 3 Medium.

    python scripts/edit_sd3.py --out outputs/sd3                       # the paper's SD3 examples
    python scripts/edit_sd3.py --cases my_cases.yaml --out outputs/sd3 [--only NAME ...] [--seeds 0 1] [--skip-existing]

A case file is a YAML list of entries with name, image (relative to the YAML file), source_prompt, target_prompt and
optionally subject and seed / seeds (default file: examples/image_apps/sd3.yaml). Without --seeds each case runs at
its own seed(s), 0 if absent. Other paths are relative to the working directory. Results: <out>/<name>/seed<k>.png
and <out>/<name>/seed<k>.json (region sizes, NFE, timings). The image is edited at its own size (cropped to a
multiple of 16); the paper's SD3 edits are 512 x 512.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import ultraedit  # noqa: E402  (sets the deterministic BLAS workspace before torch is imported)

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

DEFAULT_CASES = os.path.join(REPO, "examples", "image_apps", "sd3.yaml")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", default=[DEFAULT_CASES], help="YAML case files (default: the SD3 examples)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--only", nargs="+", help="case names to run (default: all)")
    ap.add_argument("--seeds", type=int, nargs="+", help="seeds (default: the seed / seeds of each case, else 0)")
    ap.add_argument("--skip-existing", "--skip_existing", dest="skip_existing", action="store_true",
                    help="skip results that already exist")
    ap.add_argument("--model-id", "--model_id", dest="model_id", default=None,
                    help="default stabilityai/stable-diffusion-3-medium-diffusers")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    # validate everything before loading the model
    for f in a.cases:
        if not os.path.isfile(f):
            ap.error(f"case file not found: {f}")
    cases = ultraedit.read_cases(a.cases)
    names = a.only or list(cases)
    missing = [n for n in names if n not in cases]
    if missing:
        ap.error(f"unknown case names: {missing} (available: {list(cases)})")
    jobs = []
    for name in names:
        c = cases[name]
        for key in ("image", "source_prompt", "target_prompt"):
            if not c.get(key):
                ap.error(f"case {name}: missing {key}")
        if not os.path.isfile(c["image"]):
            ap.error(f"case {name}: image not found: {c['image']}")
        seeds = a.seeds or c.get("seeds") or [int(c.get("seed", 0))]
        todo = [s for s in seeds if not (a.skip_existing and os.path.exists(os.path.join(a.out, name, f"seed{s}.png")))]
        if todo:
            jobs.append((name, c, todo))
    if not jobs:
        print("nothing to do")
        return

    import ultraedit.sd3 as ue3
    kw = {"model_id": a.model_id} if a.model_id else {}
    ed = ue3.load_editor(**kw, device=a.device)
    n = 0
    for name, c, seeds in jobs:
        src = ue3.prepare_source(ed, c["image"])
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        for seed in seeds:
            t = time.time()
            res = ue3.edit(ed, c, seed=seed, src=src)
            stem = os.path.join(a.out, name, f"seed{seed}")
            res.image.save(stem + ".png")
            with open(stem + ".json", "w") as f:
                json.dump(res.info, f, indent=1, default=str)
            print(f"{name} seed {seed}: {stem}.png ({res.info['nfe']} NFE, {time.time() - t:.1f} s)", flush=True)
            n += 1
    print(f"{n} edits -> {a.out}")


if __name__ == "__main__":
    main()
