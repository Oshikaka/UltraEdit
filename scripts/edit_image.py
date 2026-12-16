#!/usr/bin/env python
"""Edit images with UltraEdit on FLUX.1-dev.

One image:
    python scripts/edit_image.py --image examples/image/inputs/peacock.png --subject "a peacock" \
        --source-prompt "A peacock dragging its long tail on green grass." \
        --target-prompt "A peacock fanning its tail on green grass." --out outputs/image

A case file (YAML list of name, image, source_prompt, target_prompt[, subject][, seed | seeds]; default
examples/image/teaser.yaml):
    python scripts/edit_image.py --cases examples/image/teaser.yaml --out outputs/image [--only NAME ...] [--seeds 0 1]

Results: <out>/<name>/seed<k>.png and seed<k>.json (region sizes, NFE, timings), with --save-latent also seed<k>.pt
(final latent). <name> is the case name, or with --image the --name option (default: the image file name without
extension). Without --seeds, each case runs with its own `seeds` list or `seed` (0 if absent). Relative paths on the
command line are relative to the current directory; image paths in a case file are relative to the case file.
Chains of edits (examples/image_apps/sequential.yaml) run with ultraedit.apps.sequential (notebook 03); moves with
scripts/move_subject.py.
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
import ultraedit as ue  # noqa: E402  (sets the deterministic BLAS workspace before torch is imported)

DEFAULT_CASES = os.path.join(REPO, "examples", "image", "teaser.yaml")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", help="YAML case files (default: examples/image/teaser.yaml)")
    ap.add_argument("--image", help="one input image (instead of --cases)")
    ap.add_argument("--source-prompt", "--source_prompt", dest="source_prompt")
    ap.add_argument("--target-prompt", "--target_prompt", dest="target_prompt")
    ap.add_argument("--subject", default=None, help="phrase of the source prompt that names the edited subject")
    ap.add_argument("--name", default=None, help="output name with --image (default: the image file name)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--only", nargs="+", help="case names to run (--cases)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--skip-existing", "--skip_existing", dest="skip_existing", action="store_true")
    ap.add_argument("--save-latent", "--save_latent", dest="save_latent", action="store_true")
    ap.add_argument("--model-id", "--model_id", dest="model_id", default="black-forest-labs/FLUX.1-dev")
    ap.add_argument("--device", default="cuda")
    return ap, ap.parse_args(argv)


def collect_jobs(ap, args):
    """Validate everything that can be checked without the model -> [(name, case, seeds)]."""
    if os.path.splitext(args.out)[1].lower() in (".png", ".jpg", ".jpeg", ".webp"):
        ap.error(f"--out is a folder (results go to <out>/<name>/seed<k>.png), got {args.out!r}")
    if args.image:
        if args.cases or args.only:
            ap.error("--image cannot be combined with --cases / --only")
        if not (args.source_prompt and args.target_prompt):
            ap.error("--image needs --source-prompt and --target-prompt")
        if not os.path.isfile(args.image):
            ap.error(f"image not found: {args.image}")
        name = args.name or os.path.splitext(os.path.basename(args.image))[0]
        case = dict(name=name, image=os.path.abspath(args.image), source_prompt=args.source_prompt,
                    target_prompt=args.target_prompt, subject=args.subject)
        return [(name, case, args.seeds or [0])]
    if args.source_prompt or args.target_prompt or args.subject or args.name:
        ap.error("--source-prompt / --target-prompt / --subject / --name go with --image")
    files = args.cases or [DEFAULT_CASES]
    for f in files:
        if not os.path.isfile(f):
            ap.error(f"case file not found: {f}")
    cases = ue.read_cases(files)
    names = args.only or list(cases)
    unknown = [n for n in names if n not in cases]
    if unknown:
        ap.error(f"unknown case name(s) {unknown}; the case files hold {list(cases)}")
    jobs = []
    for n in names:
        c = cases[n]
        if "prompts" in c and "source_prompt" not in c:
            ap.error(f"{n} is a chain of edits (a `prompts` list); run it with ultraedit.apps.sequential (notebook 03)")
        if "kind" in c or "move_to" in c:
            ap.error(f"{n} is a move case; run it with scripts/move_subject.py")
        missing = [k for k in ("image", "source_prompt", "target_prompt") if not c.get(k)]
        if missing:
            ap.error(f"{n}: missing {', '.join(missing)}")
        if not os.path.isfile(c["image"]):
            ap.error(f"{n}: image not found: {c['image']}")
        seeds = args.seeds or c.get("seeds") or [int(c.get("seed", 0))]
        jobs.append((n, c, [int(s) for s in seeds]))
    return jobs


def main(argv=None):
    ap, args = parse_args(argv)
    jobs = collect_jobs(ap, args)
    jobs = [(n, c, [s for s in seeds if not (args.skip_existing and os.path.exists(f"{args.out}/{n}/seed{s}.png"))])
            for n, c, seeds in jobs]
    jobs = [j for j in jobs if j[2]]
    if not jobs:
        print("nothing to do (all outputs exist)")
        return

    import torch
    ed = ue.load_editor(args.model_id, device=args.device)
    n_done = 0
    for name, c, seeds in jobs:
        src = ue.prepare_source(ed, c["image"])
        os.makedirs(f"{args.out}/{name}", exist_ok=True)
        for s in seeds:
            print(f"[{time.strftime('%H:%M:%S')}] {name} seed {s}", flush=True)
            res = ue.edit(ed, c, seed=s, src=src)
            res.image.save(f"{args.out}/{name}/seed{s}.png")
            with open(f"{args.out}/{name}/seed{s}.json", "w") as f:
                json.dump(res.info, f, indent=1, default=str)
            if args.save_latent:
                torch.save(dict(z=res.latent.float().cpu(), x_src=src.latent.float().cpu()),
                           f"{args.out}/{name}/seed{s}.pt")
            print(f"   region {res.info.get('mu_frac_start')} -> {res.info.get('mu_frac_tr')}, NFE {res.info['nfe']}, "
                  f"{res.info['secs']} s", flush=True)
            n_done += 1
    print(f"{n_done} edits -> {args.out}")


if __name__ == "__main__":
    main()
