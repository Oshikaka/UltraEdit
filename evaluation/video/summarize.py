#!/usr/bin/env python
"""The video table of the paper from the per-edit results of the metric scripts.

    python evaluation/video/summarize.py \
        --five-official results/five_official.csv --nrv-official results/nrv_official.csv \
        --background results/five_bg.csv results/nrvbench_bg.csv results/ivebench_bg.csv \
        --action-success results/ivebench_as.csv --vefx results/ivebench_vefx.csv \
        --judges results/judge/openai__gpt-5.5.jsonl results/judge/anthropic__${OPUS_MODEL}.jsonl \
        --out results/video_table.md

Columns (every input is optional; missing ones are left out):
  FiVE-Bench   FiVE-Acc (%): five_acc of five_official.py, per category mean x 100, unweighted mean over the 6 categories
               (the official aggregation); CLIP_e: clip_similarity_target_image_edit_part, same aggregation.
  NRVBench     NRVE-Acc: 20 x phys_dyn_top_tier, per category mean, unweighted mean over the 6 categories, then the
               mean over the judges (Qwen2.5-VL 7B, 32B, 72B); S_instr: the same with 100 x instruction_qa.
  IVEBench     AS (%): action success x 100; IF: VEFX-Reward instruction following (1-4); per edit the mean over the
               runs (seeds), then the mean over the edits.
  all          judge columns (%): edit_success x 100 of each judge's answers (per edit the mean over the runs, then over
               the edits); BG (dB): background PSNR gated by the --gate-judge's edit success, i.e. per run 0 for a
               failed edit and the PSNR for a successful one, per edit the mean over the runs, then over the edits.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

CATS = {"five": ["rigid_swap", "nonrigid_swap", "color", "material", "add", "remove"],
        "nrvbench": ["asb", "cts", "dso", "gsf", "hff", "lfs"]}
JUDGES = ("7B", "32B", "72B")
LABEL = {"five": "FiVE-Bench", "nrvbench": "NRVBench", "ivebench": "IVEBench motion"}


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def rows(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def macro(R, col, cats, scale):
    """Official aggregation: per category mean (nan skipped) x scale, unweighted mean over the categories.
    Returns (value, edits with a value, the same count as runs: one run per edit)."""
    per = []
    for c in cats:
        v = [f(r.get(col)) for r in R if r["category"] == c]
        v = [x for x in v if not np.isnan(x)]
        if v:
            per.append(np.mean(v) * scale)
    n = sum(1 for r in R if not np.isnan(f(r.get(col))))
    return float(np.mean(per)) if per else np.nan, n, n


def per_edit_mean(values):
    """{(id, seed): value} -> (mean over edits of the per-edit nanmean over seeds, edits with a value,
    (id, seed) pairs with a value)."""
    by = defaultdict(list)
    for (i, _), v in values.items():
        by[i].append(v)
    m = [np.nanmean(v) for v in by.values() if np.isfinite(v).any()]
    pairs = sum(1 for v in values.values() if np.isfinite(v))
    return float(np.mean(m)) if m else np.nan, len(m), pairs


def read_judge(path):
    """{(benchmark, id, seed): edit_success (0/1)} of the valid answers (a later line wins)."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("ok"):
                out[(d["benchmark"], d["id"], int(d["seed"]))] = float(bool(d["edit_success"]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--five-official", "--five_official", dest="five_official")
    ap.add_argument("--nrv-official", "--nrv_official", dest="nrv_official")
    ap.add_argument("--background", nargs="*", default=[], help="background.py CSVs (any benchmarks)")
    ap.add_argument("--action-success", "--action_success", dest="action_success", nargs="*", default=[])
    ap.add_argument("--vefx", nargs="*", default=[])
    ap.add_argument("--judges", nargs="*", default=[], help="api_judge.py result files (<provider>__<model>.jsonl)")
    ap.add_argument("--gate-judge", "--gate_judge", dest="gate_judge", default=None,
                    help="judge whose edit success gates BG (file stem; default: the GPT-5.5 file among --judges, as in "
                         "the paper)")
    ap.add_argument("--seed", type=int, default=0, help="FiVE-Bench / NRVBench run seed to report (default 0)")
    ap.add_argument("--out", default=None, help="markdown file to write (a .json with the numbers goes next to it)")
    a = ap.parse_args(argv)
    for p in [a.five_official, a.nrv_official] + a.background + a.action_success + a.vefx + a.judges:
        if p and not os.path.exists(p):
            ap.error(f"{p} not found")
    T = defaultdict(dict)                      # benchmark -> column -> (value, n)

    if a.five_official:
        R = [r for r in rows(a.five_official) if int(r["seed"]) == a.seed]
        v, n, k = macro(R, "five_acc", CATS["five"], 100)
        T["five"]["FiVE-Acc (%)"] = (v, n, k)
        T["five"]["CLIP_e (x100)"] = macro(R, "clip_similarity_target_image_edit_part", CATS["five"], 1)
    if a.nrv_official:
        R = [r for r in rows(a.nrv_official) if int(r["seed"]) == a.seed]
        for name, col, scale in (("NRVE-Acc", "phys_dyn_top_tier", 20), ("S_instr", "instruction_qa", 100)):
            per = {j: macro(R, f"{col}@{j}", CATS["nrvbench"], scale) for j in JUDGES if R and f"{col}@{j}" in R[0]}
            for j, x in per.items():
                T["nrvbench"][f"{name} {j}"] = x
            if per:
                n = min(x[1] for x in per.values())
                T["nrvbench"][f"{name} (mean of {len(per)} judges)"] = (
                    float(np.mean([x[0] for x in per.values()])), n, n)
    for path in a.action_success:
        for b, vals in _group(rows(path), "action_success").items():
            v, n, k = per_edit_mean(vals)
            T[b]["AS (%)"] = (100 * v, n, k)
    for path in a.vefx:
        for b, vals in _group(rows(path), "vefx_IF").items():
            T[b]["IF (1-4)"] = per_edit_mean(vals)
    judges = {os.path.splitext(os.path.basename(p))[0]: read_judge(p) for p in a.judges}
    for name, ans in judges.items():
        by = defaultdict(dict)
        for (b, i, s), v in ans.items():
            if b in ("five", "nrvbench") and s != a.seed:
                continue
            by[b][(i, s)] = v
        for b, vals in by.items():
            v, n, k = per_edit_mean(vals)
            T[b][f"{name} success (%)"] = (100 * v, n, k)
    gate = a.gate_judge
    if gate is None and judges:
        gpt = [k for k in judges if "gpt-5.5" in k]
        if len(gpt) != 1:
            ap.error(f"pass --gate-judge (one of {list(judges)}): the paper gates BG by GPT-5.5")
        gate = gpt[0]
    if gate and gate not in judges:
        ap.error(f"--gate-judge {gate} is not one of --judges ({list(judges)})")
    for path in a.background:
        for b, vals in _group(rows(path), "bg_psnr").items():
            if b in ("five", "nrvbench"):
                vals = {k: v for k, v in vals.items() if k[1] == a.seed}
            T[b]["BG ungated (dB)"] = per_edit_mean(vals)
            if gate:
                g = {}
                keys = set(vals) | {(i, s) for (bb, i, s) in judges[gate] if bb == b and
                                    (b == "ivebench" or s == a.seed)}
                for k in keys:
                    ok = judges[gate].get((b,) + k, np.nan)
                    g[k] = 0.0 if ok == 0 else vals.get(k, np.nan) * ok   # a failed edit scores 0, even without a BG value
                T[b][f"BG (dB, gated by {gate})"] = per_edit_mean(g)

    expected = {"five": (419, 419), "nrvbench": (180, 180), "ivebench": (59, 177)}    # (edits, runs)
    L = ["# UltraEdit video evaluation", "", "n = edits with a value / runs (edit x seed) with a value; expected "
         "FiVE-Bench 419 / 419, NRVBench 180 / 180, IVEBench 59 / 177. Fewer is flagged as partial.", ""]
    out = {}
    for b in ("five", "nrvbench", "ivebench"):
        if not T.get(b):
            continue
        L += [f"## {LABEL[b]}", "", "| column | value | n (edits / runs) |", "|---|---|---|"]
        for k, (v, n, runs) in T[b].items():
            partial = n < expected[b][0] or runs < expected[b][1]
            L.append(f"| {k} | {v:.2f} | {n} / {runs}{' (partial)' if partial else ''} |")
            out.setdefault(b, {})[k] = dict(value=None if np.isnan(v) else round(float(v), 4), n=int(n), runs=int(runs),
                                            partial=bool(partial))
        L.append("")
    txt = "\n".join(L)
    print(txt)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
        with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)


def _group(R, col):
    """{benchmark: {(id, seed): value}}; rows with seed 'source' are skipped."""
    out = defaultdict(dict)
    for r in R:
        if r.get("seed") in (None, "", "source") or col not in r:
            continue
        out[r["benchmark"]][(r["id"], int(r["seed"]))] = f(r[col])
    return out


if __name__ == "__main__":
    main()
