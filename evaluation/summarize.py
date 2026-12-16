#!/usr/bin/env python
"""Benchmark numbers of one run from its per-edit results.

    python evaluation/summarize.py --benchmark sprite --run runs/sprite
    python evaluation/summarize.py --benchmark pie --data PIE-Bench_v1 --run runs/pie --out runs/pie/summary.json

Reads the files that qwen_judge.py, background.py and api_judge.py wrote into the run folder (with their shard files)
and prints the numbers of one seed (--seed, default: the protocol seed):

SPRITE (491 edits; Comp. and Id@Edit over the 461 edits that keep their subject, i.e. all but delete and swap)
  Edit      edit success: for each of Qwen2.5-VL-7B and -32B, (p_check + p_edit) / 2; the edit passes when the mean of
            the two is >= 0.5
  Comp.     the edit passes, the 7B judge keeps the identity (p_identity > 0.5) and the 32B judge sees no artifact
            (p_artifact < 0.5)
  Id@Edit   mean of 1[pass] x p_identity (7B): a failed edit scores 0
  BG@Edit   mean of 1[pass] x background PSNR (dB): a failed edit scores 0 dB
PIE-Bench (700 edits)
  VQA       mean P(yes) of Qwen2.5-VL-7B for 'Does this figure show "<target prompt>"?' on the output
  BG@Edit   mean of 1[VQA >= 50] x PSNR of the unedited part, over the 404 edits that have an unedited part (556) and
            whose source does not already pass the check (152 listed in evaluation/pie_source_pass.txt)
API judges (both benchmarks): success = rate of edit_success, one column per results file of api_judge.py (or per
file of stored judgments given with --api; rows of other methods are left out, see --api-method).

A number is only computed when every edit it needs has a result for the seed; otherwise the gap is printed and the
exit status is 1. --judges 7b (or 32b) computes the SPRITE numbers from one judge on purpose (Comp. then takes
p_artifact from that judge). Rates are printed in percent. --subset not-written-for-paper restricts SPRITE to the 420
edits that were not written for the paper's figures.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
from evaluation.benchmarks import SEEDS, load, pie_mask  # noqa: E402
from evaluation.results import read_csv, read_jsonl  # noqa: E402

PIE_SOURCE_PASS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pie_source_pass.txt")


def num(row, col):
    try:
        v = float(row[col])
        return v if math.isfinite(v) else float("nan")
    except (KeyError, TypeError, ValueError):
        return float("nan")


def table(path, ids, seed, cols, name, problems):
    """{id: row} of one seed if every id has a row with finite values in cols, else None (the gap goes to
    problems)."""
    rows = {i: r for (i, s), r in read_csv(path).items() if s == seed}
    missing = [i for i in ids if i not in rows or not all(math.isfinite(num(rows[i], c)) for c in cols)]
    if missing:
        problems.append(f"{name}: {len(ids) - len(missing)}/{len(ids)} edits for seed {seed} in {path} "
                        f"(missing e.g. {missing[:3]})")
        return None
    return rows


def sprite_numbers(edits, args, problems):
    ids = [e["id"] for e in edits]
    keep = [e["id"] for e in edits if e["keeps_subject"]]
    paths = {"7b": args.qwen7b or os.path.join(args.run, "qwen_7b.csv"),
             "32b": args.qwen32b or os.path.join(args.run, "qwen_32b.csv")}
    q = {j: table(paths[j], ids, args.seed, ["p_check", "p_edit", "p_identity", "p_artifact"],
                  f"Qwen2.5-VL-{j.upper()}", problems) for j in args.judges}
    R = {"n": {}}
    if any(t is None for t in q.values()):
        return R
    passed = {i: float(np.mean([(num(t[i], "p_check") + num(t[i], "p_edit")) / 2 for t in q.values()]) >= 0.5)
              for i in ids}
    ident = q["7b"] if "7b" in q else q["32b"]       # the paper: p_identity of 7B, p_artifact of 32B
    art = q["32b"] if "32b" in q else q["7b"]
    R["Edit"] = 100 * float(np.mean([passed[i] for i in ids]))
    R["Comp."] = 100 * float(np.mean([passed[i] and num(ident[i], "p_identity") > 0.5
                                      and num(art[i], "p_artifact") < 0.5 for i in keep]))
    R["Id@Edit"] = 100 * float(np.mean([passed[i] * num(ident[i], "p_identity") for i in keep]))
    R["n"].update({"Edit": len(ids), "Comp.": len(keep), "Id@Edit": len(keep)})
    R["judges"] = list(q)
    bg = table(args.background or os.path.join(args.run, "background.csv"), ids, args.seed, [], "background", problems)
    if bg is not None:
        v = np.array([num(bg[i], "bg_psnr") if passed[i] else 0.0 for i in ids])
        if not np.isfinite(v).all():
            print(f"warning: {int((~np.isfinite(v)).sum())} passed edits have no finite background PSNR (identical "
                  "background or no background pixels); BG@Edit leaves them out", file=sys.stderr)
        R["BG@Edit"], R["n"]["BG@Edit"] = float(np.nanmean(v)), int(np.isfinite(v).sum())
    return R


def pie_numbers(edits, args, problems):
    ids = [e["id"] for e in edits]
    R = {"n": {}}
    q7 = table(args.qwen7b or os.path.join(args.run, "qwen_7b.csv"), ids, args.seed, ["p_check"], "Qwen2.5-VL-7B",
               problems)
    if q7 is None:
        return R
    vqa = {i: 100 * num(q7[i], "p_check") for i in ids}
    R["VQA"], R["judges"] = float(np.mean(list(vqa.values()))), ["7b"]
    R["n"]["VQA"] = len(ids)
    with open(PIE_SOURCE_PASS, encoding="utf-8") as f:
        source_pass = {line.strip() for line in f if line.strip() and not line.startswith("#")}
    sel = [e["id"] for e in edits if (1 - pie_mask(e["mask"])).sum() > 0 and e["id"] not in source_pass]
    bg = table(args.background or os.path.join(args.run, "background.csv"), sel, args.seed, ["bg_psnr"], "background",
               problems)
    if bg is not None:
        R["BG@Edit"] = float(np.mean([num(bg[i], "bg_psnr") if vqa[i] >= 50 else 0.0 for i in sel]))
        R["n"]["BG@Edit"] = len(sel)
    return R


def api_files(args):
    """{column name: [files]}: the run's api_*.jsonl (shard files grouped), or the files given with --api."""
    if args.api is not None:
        out = {}
        for p in args.api:
            b = os.path.basename(p)
            name = b[4:-6] if b.startswith("api_") else os.path.basename(os.path.dirname(os.path.abspath(p)))
            out.setdefault(re.sub(r"\.shard\d+-of-\d+$", "", name), []).append(p)
        return out
    groups = {}
    for p in sorted(glob.glob(os.path.join(args.run, "api_*.jsonl"))):
        groups.setdefault(re.sub(r"\.shard\d+-of-\d+$", "", os.path.basename(p)[4:-6]), []).append(p)
    return groups


def api_numbers(edits, args, R, problems):
    ids = {e["id"] for e in edits}
    for name, files in api_files(args).items():
        ans = {}
        for p in files:
            for d in read_jsonl(p, all_shards=False):
                eid = d.get("id", d.get("edit_id"))
                if (not d.get("ok") or eid not in ids or int(d.get("seed", -1)) != args.seed
                        or d.get("benchmark", args.benchmark) != args.benchmark
                        or ("method" in d and d["method"] != args.api_method)):
                    continue
                ans[eid] = float(bool(d["edit_success"]))   # the last valid answer wins
        if not ans:
            continue
        if len(ans) < len(ids):
            problems.append(f"API {name}: {len(ans)}/{len(ids)} edits answered for seed {args.seed}")
            continue
        R[f"API {name}"] = 100 * float(np.mean(list(ans.values())))
        R["n"][f"API {name}"] = len(ans)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=("sprite", "pie"))
    ap.add_argument("--data", default=None, help="as in run_ultraedit.py (PIE-Bench folder; SPRITE local copy)")
    ap.add_argument("--run", required=True, help="run folder with the per-edit result files")
    ap.add_argument("--seed", type=int, default=None, help="output seed (default: the protocol seed)")
    ap.add_argument("--judges", nargs="+", choices=("7b", "32b"), default=None,
                    help="Qwen2.5-VL judges for SPRITE (default: 7b 32b, as in the paper)")
    ap.add_argument("--qwen7b", default=None, help="default: <run>/qwen_7b.csv")
    ap.add_argument("--qwen32b", default=None, help="default: <run>/qwen_32b.csv")
    ap.add_argument("--background", default=None, help="default: <run>/background.csv")
    ap.add_argument("--api", nargs="*", default=None,
                    help="API judge results files (default: <run>/api_*.jsonl); stored judgment files with an "
                    "edit_id and a method per line are accepted too")
    ap.add_argument("--api-method", "--api_method", dest="api_method", default="ultraedit",
                    help="the method whose rows are read from files that hold several methods")
    ap.add_argument("--subset", default="all", choices=("all", "not-written-for-paper"), help="SPRITE edits to use")
    ap.add_argument("--out", default=None, help="also write the numbers to this JSON file")
    args = ap.parse_args(argv)
    if args.benchmark == "pie" and not args.data:
        ap.error("--benchmark pie needs --data <PIE-Bench folder>")
    if args.subset != "all" and args.benchmark != "sprite":
        ap.error("--subset applies to SPRITE")
    if args.judges and args.benchmark == "pie" and args.judges != ["7b"]:
        ap.error("PIE-Bench uses the 7B judge only")
    args.judges = args.judges or (["7b", "32b"] if args.benchmark == "sprite" else ["7b"])
    args.seed = SEEDS[args.benchmark] if args.seed is None else args.seed
    try:
        edits = load(args.benchmark, args.data)
    except (FileNotFoundError, ValueError) as e:
        ap.error(str(e))
    if args.subset == "not-written-for-paper":
        edits = [e for e in edits if not e["written_for_paper"]]

    problems = []
    R = sprite_numbers(edits, args, problems) if args.benchmark == "sprite" else pie_numbers(edits, args, problems)
    api_numbers(edits, args, R, problems)

    print(f"{args.benchmark} ({len(edits)} edits{'' if args.subset == 'all' else ', ' + args.subset}), seed "
          f"{args.seed}, run {args.run}")
    judges = " + ".join(f"Qwen2.5-VL-{j.upper()}" for j in R.get("judges", []))
    shown = [k for k in ("Edit", "VQA", "Comp.", "Id@Edit", "BG@Edit") if k in R]
    for k in shown + sorted(k for k in R if k.startswith("API ")):
        val = f"{R[k]:7.2f} dB" if k.startswith("BG") else f"{R[k]:6.1f} % "
        by = f", {judges}" if k in shown else ""
        print(f"  {k:24s} {val}  (over {R['n'][k]} edits{by})")
    for p in problems:
        print(f"  not computed: {p}")
    R.update(seed=args.seed, benchmark=args.benchmark, subset=args.subset, incomplete=problems)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(R, f, indent=1)
        print(f"-> {args.out}")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
