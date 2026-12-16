#!/usr/bin/env python
"""Edit speech with UltraEdit on F5-TTS.

One edit (the reference is another sentence of the same speaker, F5's in-context condition):
    python scripts/edit_speech.py --audio examples/speech/polly.flac \
        --text "Polly sat up very straight, and whisked off the tears quickly." \
        --reference-audio examples/speech/polly_ref.flac \
        --reference-text "Frank sat up until a late hour reading the Sunday newspapers." \
        --target-text "Polly sat up very straight, and whisked off the crumbs quickly." --out outputs/speech
    (a rate edit keeps --target-text equal to --text and sets --speed, e.g. 1.35)

A case file (YAML list of name, input_audio, source_text, reference_audio, reference_text, target_text[, speed][, seed];
default: the examples):
    python scripts/edit_speech.py [--cases examples/speech/cases.yaml] --out outputs/speech [--only NAME ...] [--seeds 0 1]

Edits go to <out>/<name>/seed<k>.wav (24 kHz, 16-bit) and seed<k>.json (texts, edit operations, region on the output
frames); --save-mel also writes seed<k>.npy (F5 log-mel of the output, float32). Without --seeds each case runs with
its own `seed` field (0 if absent). Relative paths on the command line are relative to the working directory; paths
inside a case file are relative to that file. Write numbers and symbols in the transcripts as words.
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


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", help="YAML case files (default: examples/speech/cases.yaml)")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="case names to run")
    ap.add_argument("--audio", help="source speech (one edit)")
    ap.add_argument("--text", help="transcript of --audio")
    ap.add_argument("--reference-audio", "--reference_audio", dest="reference_audio",
                    help="another sentence of the same speaker")
    ap.add_argument("--reference-text", "--reference_text", dest="reference_text")
    ap.add_argument("--target-text", "--target_text", dest="target_text")
    ap.add_argument("--speed", type=float, default=1.0, help="speaking rate of a rate edit (target text = text)")
    ap.add_argument("--name", default=None, help="output folder name of one edit (default: the audio's file stem)")
    ap.add_argument("--seeds", type=int, nargs="+", metavar="K", help="default: the seed of each case (0 for --audio)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--skip-existing", "--skip_existing", dest="skip_existing", action="store_true")
    ap.add_argument("--save-mel", "--save_mel", dest="save_mel", action="store_true")
    ap.add_argument("--device", default="cuda")
    return ap, ap.parse_args()


def check_case(ap, c, what):
    from ultraedit.speech.align import tokens, words_only
    missing = [k for k in ("input_audio", "source_text", "reference_audio", "reference_text", "target_text")
               if not c.get(k)]
    if missing:
        ap.error(f"{what}: missing {missing}")
    for k in ("input_audio", "reference_audio"):
        if not os.path.isfile(c[k]):
            ap.error(f"{what}: {k} not found: {c[k]}")
    for k in ("source_text", "reference_text", "target_text"):
        if not words_only(c[k]):
            ap.error(f"{what}: {k} has no words")
    speed = float(c.get("speed", 1.0))
    if speed <= 0:
        ap.error(f"{what}: speed must be positive")
    if speed != 1.0 and tokens(c["source_text"]) != tokens(c["target_text"]):
        ap.error(f"{what}: speed applies only to a rate edit (target text equal to the source text)")


def jobs_from_args(ap, args):
    """Validate the inputs before the model is loaded -> [(name, case, seeds)]."""
    from ultraedit.speech import read_cases
    single = (args.audio, args.text, args.reference_audio, args.reference_text, args.target_text)
    if args.cases and any(single):
        ap.error("use either --cases or --audio (with --text, --reference-audio, --reference-text, --target-text)")
    if any(single):
        c = dict(input_audio=args.audio and os.path.abspath(args.audio), source_text=args.text,
                 reference_audio=args.reference_audio and os.path.abspath(args.reference_audio),
                 reference_text=args.reference_text, target_text=args.target_text, speed=args.speed)
        check_case(ap, c, "--audio")
        return [(args.name or Path(args.audio).stem, c, args.seeds or [0])]
    if args.name or args.speed != 1.0:
        ap.error("--name / --speed go with --audio (cases set `speed` in the YAML)")
    files = args.cases or [str(REPO / "examples" / "speech" / "cases.yaml")]
    for f in files:
        if not os.path.isfile(f):
            ap.error(f"--cases: file not found: {f}")
    cases = read_cases(files)
    unknown = [n for n in args.only or [] if n not in cases]
    if unknown:
        ap.error(f"unknown case name(s) {unknown}; available: {list(cases)}")
    jobs = []
    for name in args.only or list(cases):
        check_case(ap, cases[name], f"case {name}")
        jobs.append((name, cases[name], args.seeds or [int(cases[name].get("seed", 0))]))
    return jobs


def main():
    ap, args = parse()
    jobs = jobs_from_args(ap, args)
    out = Path(args.out)
    if args.skip_existing:
        jobs = [(n, c, [s for s in seeds if not (out / n / f"seed{s}.wav").exists()]) for n, c, seeds in jobs]
        jobs = [j for j in jobs if j[2]]
        if not jobs:
            print("nothing to do")
            return

    import numpy as np
    import soundfile as sf
    from ultraedit.speech import SR, edit_speech, load_editor, prepare_source
    ed = load_editor(device=args.device)
    sources, n_done = {}, 0
    for name, c, seeds in jobs:
        key = (c["input_audio"], c["source_text"], c["reference_audio"], c["reference_text"])
        if key not in sources:
            sources[key] = prepare_source(ed, *key)
        (out / name).mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            t0 = time.time()
            res = edit_speech(ed, sources[key], c["target_text"], speed=float(c.get("speed", 1.0)), seed=seed)
            sf.write(out / name / f"seed{seed}.wav", res.wav, SR, subtype="PCM_16")
            if args.save_mel:
                np.save(out / name / f"seed{seed}.npy", res.mel[0].cpu().numpy())
            res.info.update(case=name, secs=round(time.time() - t0, 2))
            with open(out / name / f"seed{seed}.json", "w") as f:
                json.dump(res.info, f)
            print(f"{name} seed {seed}: {len(res.info['ops'])} edit op(s), region {res.info['R_frac']} of the "
                  f"frames, {res.info['secs']} s", flush=True)
            n_done += 1
    print(f"{n_done} edits -> {out}")


if __name__ == "__main__":
    main()
