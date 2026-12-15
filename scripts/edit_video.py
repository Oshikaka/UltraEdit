#!/usr/bin/env python
"""Edit videos with UltraEdit on Wan2.1-T2V-1.3B.

    # the example cases (examples/video/cases.yaml): all of them, or some
    python scripts/edit_video.py --out outputs/video
    python scripts/edit_video.py --only cat_lie_down tram_teal --seeds 0 1 --out outputs/video
    # your own clip (4k + 1 frames, height and width multiples of 16; Wan2.1-T2V-1.3B generates 832 x 480)
    python scripts/edit_video.py --video clip.mp4 --source-prompt "A cat sitting on a sofa." \
        --target-prompt "A dog sitting on a sofa." --subject cat --subject-target dog --out outputs/video
    # regenerate a Wan2.1-generated example clip from its prompt and seed (gives a similar clip, not the identical
    # frames; the examples use the stored clips)
    python scripts/edit_video.py --generate cat --out outputs/video_sources

The example clips are downloaded from the Hugging Face dataset Oshikaka/SPRITE on first use (see
ultraedit/video/examples.py). Each result goes to <out>/<name>/seed<k>.mp4 (H.264, for viewing) and seed<k>.json
(settings), plus seed<k>.npy (exact uint8 frames) with --save-npy; <name> is the case name, or the input file name for
--video. Relative paths are relative to the current directory. Flags also accept underscores (--source_prompt).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ultraedit.video import (SCALE_BACK_MODES, edit_case, edit_video, fetch_clips, load_editor,  # noqa: E402
                             read_cases, read_frames, video_fps, write_lossless, write_mp4)
from ultraedit.video.model import MODEL_ID  # noqa: E402


def flag(ap, name, **kw):
    """Dash-style flag with its underscore spelling as an alias."""
    alias = "--" + name[2:].replace("-", "_")
    return ap.add_argument(*([name, alias] if alias != name else [name]), **kw)


def save(out_dir, name, seed, frames, meta, save_npy, fps=16):
    import numpy as np
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    write_mp4(os.path.join(d, f"seed{seed}.mp4"), frames, fps=fps)
    if save_npy:
        np.save(os.path.join(d, f"seed{seed}.npy"), frames)
    with open(os.path.join(d, f"seed{seed}.json"), "w") as f:      # written last: marks the result as complete
        json.dump(meta, f, indent=1)


def done(out_dir, name, seed):
    return os.path.exists(os.path.join(out_dir, name, f"seed{seed}.json"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    flag(ap, "--cases", default=None, help="case file (default: examples/video/cases.yaml)")
    flag(ap, "--only", nargs="+", metavar="NAME", help="run only these cases (default: all cases of --cases)")
    flag(ap, "--list", action="store_true", help="list the cases and exit")
    flag(ap, "--video", help="your own source video (.mp4 / .mkv / .npy) instead of the cases")
    flag(ap, "--source-prompt", help="--video: prompt of the source video")
    flag(ap, "--target-prompt", help="--video: prompt of the wanted result")
    flag(ap, "--subject", help="--video: subject phrase in the source prompt")
    flag(ap, "--subject-target", default=None, help="--video: subject phrase in the target prompt (default: --subject)")
    flag(ap, "--generate", nargs="+", metavar="CLIP", help="regenerate Wan2.1-generated example clips instead")
    ap.add_argument("--seeds", "--seed", type=int, nargs="+", default=None,
                    help="seeds (default: each case's seed; 0 for --video)")
    flag(ap, "--scale-back", choices=SCALE_BACK_MODES, default=None,
         help="default: each case's mode (once for --video); every_step suits appearance edits that keep the "
              "subject's motion")
    flag(ap, "--out", default="outputs/video", help="output folder")
    flag(ap, "--save-npy", action="store_true", help="also save the exact uint8 frames as .npy")
    flag(ap, "--skip-existing", action="store_true", help="skip results whose seed<k>.json exists")
    flag(ap, "--model-id", default=MODEL_ID)
    flag(ap, "--device", default="cuda")
    args = ap.parse_args()

    # validate everything before loading the model
    if args.cases and not os.path.isfile(args.cases):
        ap.error(f"--cases: no such file {args.cases}")
    cases = read_cases(os.path.abspath(args.cases) if args.cases else None)
    if args.list:
        for name, c in cases.items():
            print(f"{name:24s} seed {c['seed']}  scale_back {c['scale_back']:10s}  {c['label']:28s} {c['target_prompt']}")
        return
    if args.video and args.generate:
        ap.error("--video and --generate are exclusive")
    if (args.video or args.generate) and args.only:
        ap.error("--only selects cases; it cannot be combined with --video or --generate")
    jobs = []                                          # (name, seed)
    if args.video:
        if not (args.source_prompt and args.target_prompt and args.subject):
            ap.error("--video needs --source-prompt, --target-prompt and --subject")
        if not os.path.isfile(args.video):
            ap.error(f"--video: no such file {args.video}")
        frames = read_frames(args.video)
        n, h, w = frames.shape[:3]
        if (n - 1) % 4 or h % 16 or w % 16:
            ap.error(f"--video must have 4k + 1 frames and a height and width that are multiples of 16 "
                     f"(e.g. 41 x 480 x 832), got {n} x {h} x {w}")
        name = os.path.splitext(os.path.basename(args.video))[0]
        jobs = [(name, s) for s in (args.seeds or [0])]
    elif args.generate:
        generated = {c["clip"]: c["generated"] for c in cases.values() if c.get("generated")}
        bad = [n for n in args.generate if n not in generated]
        if bad:
            ap.error(f"not a Wan-generated example clip: {bad}; choose from {sorted(generated)}")
        jobs = [(n, generated[n]["seed"]) for n in args.generate]
    else:
        if any(v for v in (args.source_prompt, args.target_prompt, args.subject, args.subject_target)):
            ap.error("--source-prompt / --target-prompt / --subject / --subject-target need --video")
        names = args.only or list(cases)
        unknown = [n for n in names if n not in cases]
        if unknown:
            ap.error(f"unknown case(s) {unknown}; see --list")
        jobs = [(n, s) for n in names for s in (args.seeds or [cases[n]["seed"]])]
        fetch_clips({cases[n]["clip"] for n, _ in jobs}, path=os.path.abspath(args.cases) if args.cases else None)
    if args.skip_existing:
        jobs = [(n, s) for n, s in jobs if not done(args.out, n, s)]
    if not jobs:
        print("nothing to do", flush=True)
        return

    ed = load_editor(args.model_id, device=args.device)
    if args.generate:
        for name, seed in jobs:
            gen = {c["clip"]: c["generated"] for c in cases.values() if c.get("generated")}[name]
            t0 = time.time()
            fr = ed.decode(ed.generate(gen["prompt"], num_frames=gen["frames"], steps=gen["steps"], cfg=gen["cfg"],
                                       seed=seed))
            write_lossless(os.path.join(args.out, name, f"seed{seed}.mkv"), fr)
            save(args.out, name, seed, fr, dict(clip=name, generated=gen, seconds=round(time.time() - t0, 1)), False)
            print(f"{name}: {fr.shape} in {time.time() - t0:.0f} s -> {os.path.join(args.out, name)}", flush=True)
        return

    if args.video:
        fps = video_fps(args.video)
        for name, seed in jobs:
            res = edit_video(ed, frames, args.source_prompt, args.target_prompt, args.subject, args.subject_target,
                             seed=seed, scale_back=args.scale_back or "once")
            save(args.out, name, seed, res.frames, dict(video=args.video, source_prompt=args.source_prompt,
                                                        target_prompt=args.target_prompt, subject=args.subject,
                                                        subject_target=args.subject_target, **res.info),
                 args.save_npy, fps=fps)
            print(f"{name} seed {seed}: {res.info}", flush=True)
        return

    latents = {}
    for name, seed in jobs:
        case = cases[name]
        frames = read_frames(case["frames_path"])
        if case["clip"] not in latents:
            latents = {case["clip"]: ed.encode_video(frames)}       # reuse the source latent across a clip's edits
        res = edit_case(ed, case, seed=seed, scale_back=args.scale_back, frames=frames, latent=latents[case["clip"]])
        meta = {k: v for k, v in case.items() if k not in ("frames_path", "show")}
        save(args.out, name, seed, res.frames, dict(meta, **res.info), args.save_npy)
        print(f"{name} seed {seed}: {res.info}", flush=True)


if __name__ == "__main__":
    main()
