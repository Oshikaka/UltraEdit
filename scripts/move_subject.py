#!/usr/bin/env python
"""Move a subject to a point, move it and change its pose, flip it, or scale it (UltraEdit on FLUX.1-dev).

One image (pixel coordinates on the input image):
    python scripts/move_subject.py --image examples/image/inputs/zebra.png --subject "a zebra" \
        --source-prompt "A zebra with bold black and white stripes and an upright mane standing with its head lowered to the grass in green scrubland in warm low sunlight." \
        --to 128 262 --box 153 86 364 438 --out outputs/move
    options: --box X0 Y0 X1 Y1 (source subject box; default: the CLIPSeg box of --subject)
             --target-prompt "..." (move + pose: the prompt with the new pose; combines with --to / --flip / --scale)
             --point bottom (--to is the target of the box's bottom center)   --flip   --scale 1.5 [--scale-anchor bottom]
             --shadow (also erase the subject's cast shadow)   --name NAME (output name; default: the image file name)

A case file (default examples/image/move.yaml; fields in ultraedit/apps/move.py):
    python scripts/move_subject.py --cases examples/image/move.yaml --out outputs/move [--only NAME ...] [--seeds 0]

Results: <out>/<name>/seed<k>.png and seed<k>.json; <out>/<name>/moved_source.png is the decoded moved source X_w.
Relative paths on the command line are relative to the current directory; image paths in a case file are relative to
the case file.
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
import ultraedit as ue  # noqa: E402  (sets the deterministic BLAS workspace before torch is imported)

DEFAULT_CASES = os.path.join(REPO, "examples", "image", "move.yaml")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", help="YAML case files (default: examples/image/move.yaml)")
    ap.add_argument("--image", help="one input image (instead of --cases)")
    ap.add_argument("--subject")
    ap.add_argument("--source-prompt", "--source_prompt", "--prompt", dest="source_prompt",
                    help="the prompt that describes the image")
    ap.add_argument("--target-prompt", "--target_prompt", dest="target_prompt", default=None,
                    help="move + pose: the prompt with the new pose")
    ap.add_argument("--box", type=float, nargs=4, default=None)
    ap.add_argument("--to", type=float, nargs=2, default=None)
    ap.add_argument("--point", choices=["center", "bottom"], default=None)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--scale-anchor", "--scale_anchor", dest="scale_anchor", choices=["center", "bottom"],
                    default="center")
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--noun", default=None, help="noun for the shadow query (default: the last word of --subject)")
    ap.add_argument("--name", default=None, help="output name with --image (default: the image file name)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--only", nargs="+", help="case names to run (--cases)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--skip-existing", "--skip_existing", dest="skip_existing", action="store_true")
    ap.add_argument("--device", default="cuda")
    return ap, ap.parse_args(argv)


def case_from_args(args):
    """The command-line move as a case: a different --target-prompt makes it a move + pose; otherwise the kind follows
    the transform (--to: move, --flip: flip, --scale: scale)."""
    pose = args.target_prompt is not None and args.target_prompt != args.source_prompt
    kind = "move_pose" if pose else ("move" if args.to is not None else ("flip" if args.flip else "scale"))
    name = args.name or os.path.splitext(os.path.basename(args.image))[0]
    c = dict(name=name, image=os.path.abspath(args.image), subject=args.subject, source_prompt=args.source_prompt,
             target_prompt=args.target_prompt or args.source_prompt, kind=kind, box=args.box, flip=args.flip,
             scale=args.scale, scale_anchor=args.scale_anchor, shadow=args.shadow, noun=args.noun)
    if args.to is not None:
        c["move_to"] = list(args.to)
    if args.point:
        c["point"] = args.point
    return c


def collect_jobs(ap, args):
    """Validate everything that can be checked without the model -> [(name, case, seeds)]."""
    from ultraedit.apps.move import check_case
    if os.path.splitext(args.out)[1].lower() in (".png", ".jpg", ".jpeg", ".webp"):
        ap.error(f"--out is a folder (results go to <out>/<name>/seed<k>.png), got {args.out!r}")
    if args.image:
        if args.cases or args.only:
            ap.error("--image cannot be combined with --cases / --only")
        if not (args.subject and args.source_prompt):
            ap.error("--image needs --subject and --source-prompt")
        if args.to is None and not args.flip and args.scale == 1.0:
            ap.error("--image needs --to, --flip or --scale")
        if not os.path.isfile(args.image):
            ap.error(f"image not found: {args.image}")
        cases = {"_": case_from_args(args)}
        names = ["_"]
    else:
        single = [k for k in ("subject", "source_prompt", "target_prompt", "box", "to", "point", "noun", "name")
                  if getattr(args, k) is not None] + [k for k in ("flip", "shadow") if getattr(args, k)]
        if single or args.scale != 1.0:
            ap.error("the move options (--subject, --source-prompt, --to, --flip, --scale, ...) go with --image")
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
        try:
            c = check_case(cases[n])
        except ValueError as e:
            ap.error(str(e))
        if not c.get("image") or not os.path.isfile(c["image"]):
            ap.error(f"{c['name']}: image not found: {c.get('image')}")
        seeds = args.seeds or c.get("seeds") or [int(c.get("seed", 0))]
        jobs.append((c["name"], c, [int(s) for s in seeds]))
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
    from ultraedit.apps import move
    ed = ue.load_editor(device=args.device)
    for name, c, seeds in jobs:
        os.makedirs(f"{args.out}/{name}", exist_ok=True)
        with torch.inference_mode():
            src = ue.prepare_source(ed, c["image"])
            geo = None
            for s in seeds:
                print(f"[{time.strftime('%H:%M:%S')}] {name} seed {s}", flush=True)
                res, geo = move.edit_move(ed, c, seed=s, src=src, geo=geo)
                res.image.save(f"{args.out}/{name}/seed{s}.png")
                with open(f"{args.out}/{name}/seed{s}.json", "w") as f:
                    json.dump(res.info, f, indent=1, default=str)
                if not os.path.exists(f"{args.out}/{name}/moved_source.png"):
                    ed.flux.decode(geo.x_w).save(f"{args.out}/{name}/moved_source.png")
                mv = res.info["move"]
                print(f"   {mv['mode']}: shift {mv['shift_px']} scale {mv['scale']} flip {mv['flip']}, "
                      f"NFE {res.info['nfe']}, {res.info['secs']} s", flush=True)


if __name__ == "__main__":
    main()
