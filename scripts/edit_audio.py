#!/usr/bin/env python
"""Edit sound clips with UltraEdit on TangoFlux.

One edit:
    python scripts/edit_audio.py --audio examples/audio/dog.flac --subject dog \
        --source-prompt "A dog barks in a quiet backyard" --target-prompt "A cat meows in a quiet backyard" \
        --seeds 1 --out outputs/audio

A case file (YAML list of name, input_audio, source_prompt, target_prompt[, subject][, seed]; default: the examples):
    python scripts/edit_audio.py [--cases examples/audio/cases.yaml] --out outputs/audio [--only NAME ...] [--seeds 0 1]

Generate a source clip from a prompt (the recipe of the generated example dog.flac):
    python scripts/edit_audio.py --generate "A dog barks three times in a quiet backyard" --seed 0 --out dog.wav

Edits go to <out>/<name>/seed<k>.wav (44.1 kHz, 16-bit) and seed<k>.json (prompts, region on the latent frames);
--save-latent also writes seed<k>.npy (final latent, float32). Without --seeds each case runs with its own `seed`
field (0 if absent). Relative paths on the command line are relative to the working directory; paths inside a case
file are relative to that file. Clips may be at most 30 s long. --generate uses 50 Euler steps and guidance 4.5 and
writes 16-bit PCM with 10 ms fades, peak -1 dBFS.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import ultraedit  # noqa: E402,F401  (sets CUBLAS_WORKSPACE_CONFIG before torch is imported)

MAX_SEC = 30.0


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", help="YAML case files (default: examples/audio/cases.yaml)")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="case names to run")
    ap.add_argument("--audio", help="input clip (one edit)")
    ap.add_argument("--source-prompt", "--source_prompt", dest="source_prompt")
    ap.add_argument("--target-prompt", "--target_prompt", dest="target_prompt")
    ap.add_argument("--subject", default=None, help="the edited sound source word(s) of the prompts, e.g. dog")
    ap.add_argument("--name", default=None, help="output folder name of one edit (default: the clip's file stem)")
    ap.add_argument("--seeds", type=int, nargs="+", metavar="K", help="default: the seed of each case (0 for --audio)")
    ap.add_argument("--out", required=True, help="output folder (edits) or output file (--generate)")
    ap.add_argument("--skip-existing", "--skip_existing", dest="skip_existing", action="store_true")
    ap.add_argument("--save-latent", "--save_latent", dest="save_latent", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--generate", metavar="PROMPT", help="generate a source clip from a prompt instead of editing")
    ap.add_argument("--seed", type=int, default=0, help="seed of --generate")
    ap.add_argument("--duration", type=float, default=10.0, help="duration of --generate in seconds (at most 30)")
    return ap, ap.parse_args()


def check_clip(ap, path, what):
    import soundfile as sf
    if not os.path.isfile(path):
        ap.error(f"{what}: file not found: {path}")
    try:
        sec = sf.info(path).duration
    except Exception as e:  # noqa: BLE001
        ap.error(f"{what}: cannot read {path}: {e}")
    if sec > MAX_SEC:
        ap.error(f"{what}: {path} is {sec:.1f} s long; TangoFlux edits at most {MAX_SEC:.0f} s, trim it first")


def jobs_from_args(ap, args):
    """Validate the inputs before the model is loaded -> [(name, case, seeds)]."""
    from ultraedit.audio import read_cases
    modes = [m for m, on in (("--generate", args.generate), ("--audio", args.audio), ("--cases", args.cases)) if on]
    if len(modes) > 1:
        ap.error(f"use only one of {', '.join(modes)}")
    if args.generate:
        if not 0 < args.duration <= MAX_SEC:
            ap.error(f"--duration must be in (0, {MAX_SEC:.0f}] s")
        return []
    if args.audio:
        if not (args.source_prompt and args.target_prompt):
            ap.error("--audio needs --source-prompt and --target-prompt")
        check_clip(ap, args.audio, "--audio")
        case = dict(input_audio=os.path.abspath(args.audio), source_prompt=args.source_prompt,
                    target_prompt=args.target_prompt, subject=args.subject)
        return [(args.name or Path(args.audio).stem, case, args.seeds or [0])]
    if args.source_prompt or args.target_prompt or args.subject or args.name:
        ap.error("--source-prompt / --target-prompt / --subject / --name go with --audio")
    files = args.cases or [str(REPO / "examples" / "audio" / "cases.yaml")]
    for f in files:
        if not os.path.isfile(f):
            ap.error(f"--cases: file not found: {f}")
    cases = read_cases(files)
    unknown = [n for n in args.only or [] if n not in cases]
    if unknown:
        ap.error(f"unknown case name(s) {unknown}; available: {list(cases)}")
    jobs = []
    for name in args.only or list(cases):
        c = cases[name]
        missing = [k for k in ("input_audio", "source_prompt", "target_prompt") if not c.get(k)]
        if missing:
            ap.error(f"case {name}: missing {missing}")
        check_clip(ap, c["input_audio"], f"case {name}")
        jobs.append((name, c, args.seeds or [int(c.get("seed", 0))]))
    return jobs


def main():
    ap, args = parse()
    jobs = jobs_from_args(ap, args)
    out = Path(args.out)
    if args.skip_existing and not args.generate:
        jobs = [(n, c, [s for s in seeds if not (out / n / f"seed{s}.wav").exists()]) for n, c, seeds in jobs]
        jobs = [j for j in jobs if j[2]]
        if not jobs:
            print("nothing to do")
            return

    import numpy as np
    from ultraedit.audio import edit_sound, generate_source, load_editor, prepare_source, save_audio
    ed = load_editor(device=args.device)
    if args.generate:
        out.parent.mkdir(parents=True, exist_ok=True)
        save_audio(out, generate_source(ed, args.generate, seed=args.seed, duration=args.duration))
        print("wrote", out)
        return

    n_done = 0
    for name, c, seeds in jobs:
        src = prepare_source(ed, c["input_audio"])
        (out / name).mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            t0 = time.time()
            res = edit_sound(ed, src, c["source_prompt"], c["target_prompt"], subject=c.get("subject"), seed=seed)
            save_audio(out / name / f"seed{seed}.wav", res.wav)
            if args.save_latent:
                np.save(out / name / f"seed{seed}.npy", res.latent[0].cpu().numpy())
            res.info.update(case=name, secs=round(time.time() - t0, 2))
            with open(out / name / f"seed{seed}.json", "w") as f:
                json.dump(res.info, f)
            print(f"{name} seed {seed}: region {res.info['R0_frac']} -> {res.info['R_frac']} of the frames, "
                  f"{res.info['secs']} s", flush=True)
            n_done += 1
    print(f"{n_done} edits -> {out}")


if __name__ == "__main__":
    main()
