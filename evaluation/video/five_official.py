#!/usr/bin/env python
"""FiVE-Bench official evaluation of a run folder.

    python evaluation/video/five_official.py --run runs/five --work eval/five --five-repo FiVE-Bench
    # one process per GPU, each with its own shard (shards split by source clip)
    CUDA_VISIBLE_DEVICES=3 python evaluation/video/five_official.py --run runs/five --work eval/five \
        --five-repo FiVE-Bench --shard 3 --num-shards 8
    python evaluation/video/five_official.py --merge --work eval/five --out results/five_official.csv

Scores <run>/<edit id>/seed<k>.mp4 (the layout of run_ultraedit.py) with FiVE-Bench's own evaluation code,
evaluation/evaluate.py and evaluation/metrics_calculator.py of https://github.com/MinghanLi/FiVE-Bench (commit dd675bd).
Pass the clone with --five-repo; nothing in it is modified or written to. The script builds the folder layout that
evaluate.py expects in the work folder (links to the mp4 files, which evaluate.py decodes with ffmpeg itself; the
annotation files of the selected edits; a config.yaml) and calls evaluate.main() in-process with these changes, none of
which changes a metric:
  - Qwen2.5-VL-7B (FiVE-Acc) runs with eager attention in the vision tower and SDPA in the language model instead of
    flash_attention_2 (flash-attn is not needed; SDPA in the vision tower is wrong on ROCm);
  - CoTracker3 (motion fidelity) is imported from its torch.hub code folder (--cotracker-code) with the checkpoint
    --cotracker-ckpt. Both defaults are where
        python -c "import torch; torch.hub.load('facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d', 'cotracker3_offline')"
    puts them ($TORCH_HOME/hub/facebookresearch_co-tracker_82e02e8.../ and $TORCH_HOME/hub/checkpoints/scaled_offline.pth);
  - ffmpeg is the binary of the imageio-ffmpeg package (linked from a new private temporary folder put first on PATH);
  - Qwen2.5-VL-7B and its processor load at the pinned revision (pins.py);
  - NIQE runs in-process with one cached pyiqa model and writes the same per-frame file (the official code starts a
    Python process per frame for files/inference_iqa.py, which computes the same pyiqa NIQE);
  - motion fidelity in the edit part takes the bounding box over the frames whose mask is not empty (the official code
    fails on an empty mask frame) and is nan when every frame is empty;
  - a metric that fails is written as nan (FiVE-Acc: all five columns), so the columns of a CSV row never shift.

The official files (evaluation/evaluate.py, evaluation/metrics_calculator.py, config.yaml, files/inference_iqa.py), the
CoTracker3 code and its checkpoint are checked against pinned hashes (pins.py) before anything is imported; a
difference stops the run unless --allow-other-code is given.

Work folder: every call makes <work>/seed<k>/run<j>/ (results/, edit_prompt/, entries.json, config.yaml, run.json and
evaluate.py's CSVs in outputs/). run.json records the run folder and the SHA-256 of every evaluated mp4. An edit that an
earlier run in <work>/seed<k> finished is skipped only if its output file is unchanged, so a call can be stopped and
resumed, shards can share one work folder, and a rerun output is evaluated again (--retry-nan also redoes metrics that
came out nan). --dry-run builds the layout and exits.

--merge reads every run in the --work folders (a later run wins; runs of different --run folders are refused unless
--allow-mixed-runs is given), writes the per-edit CSV (--out; columns id, category,
seed and evaluate.py's metric columns) and <out stem>_summary.json / .md with the official aggregation: the mean over
the edits of each category (nan skipped) times evaluate.py's scale factors (structure distance and LPIPS x 1e3, MSE
x 1e4, SSIM and motion fidelity x 1e2), then the unweighted mean over the 6 categories. FiVE-Acc stays a fraction, as
evaluate.py writes it (its scale rule never matches the column names); the FiVE paper's tables show it x 100. Columns
with fewer values than edits are flagged as partial, and edits without results are listed.

Requirements: the packages of FiVE-Bench's evaluation (torch, torchvision, transformers, accelerate, qwen-vl-utils,
torchmetrics, omegaconf, decord, einops, opencv-python, imageio) plus pyiqa and imageio-ffmpeg; one GPU.
Models load on first use: Qwen/Qwen2.5-VL-7B-Instruct and openai/clip-vit-large-patch14 (Hugging Face), DINO ViT-B/8
(torch.hub facebookresearch/dino), the LPIPS SqueezeNet weights, CoTracker3 and pyiqa's NIQE parameters.
Relative paths are relative to the current directory.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, REPO)
from evaluation.video import pins  # noqa: E402
from evaluation.video.benchmarks import FIVE_TYPES, bench_dir, load, output_path, select  # noqa: E402

METRICS = ["structure_distance", "psnr_unedit_part", "lpips_unedit_part", "mse_unedit_part", "ssim_unedit_part",
           "clip_similarity_source_image", "clip_similarity_target_image", "clip_similarity_target_image_edit_part",
           "niqe_target_image", "motion_fidelity_score", "motion_fidelity_score_edit_part", "five_acc"]
FIVE_ACC_COLUMNS = ["five_acc_yes_no", "five_acc_multi_choice", "five_acc_union", "five_acc_inter", "five_acc"]
# evaluate.py's scale factors, first match wins
SCALE = [("structure_distance", 1000), ("lpips_", 1000), ("mse_", 10000), ("ssim_", 100),
         ("motion_fidelity_score", 100)]
CATEGORIES = [FIVE_TYPES[k] for k in sorted(FIVE_TYPES)]
METHOD = "ultraedit"            # method key in evaluate.py's tables
STRIDE = 8                      # evaluate.py's frame stride on FiVE-Bench


def torch_hub_dir():
    """torch.hub's cache folder without importing torch: $TORCH_HOME/hub, else ~/.cache/torch/hub."""
    home = os.environ.get("TORCH_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME", "~/.cache"), "torch")
    return os.path.join(os.path.expanduser(home), "hub")


def columns_of(metrics):
    """evaluate.py's CSV columns of these metrics (five_acc writes five)."""
    out = []
    for m in metrics:
        out += FIVE_ACC_COLUMNS if m == "five_acc" else [m]
    return out


def scale(column):
    return next((s for k, s in SCALE if column.startswith(k) or k in column), 1)


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def save_dir(raw):
    """The result folder name evaluate.py looks for: <editing_type_id>_<target_prompt[:len(save_dir) - 2]>."""
    return f"{raw['editing_type_id']}_{raw['target_prompt'][:len(raw['save_dir']) - 2]}"


# ------------------------------------------------------------------ work folder
def new_run_dir(parent):
    """Claim the next free <parent>/run<j> (safe when several processes share the folder)."""
    os.makedirs(parent, exist_ok=True)
    taken = [int(m.group(1)) for d in os.listdir(parent) if (m := re.fullmatch(r"run(\d+)", d))]
    j = max(taken, default=-1) + 1
    while True:
        try:
            os.mkdir(os.path.join(parent, f"run{j}"))
            return os.path.join(parent, f"run{j}")
        except FileExistsError:
            j += 1


def run_dirs(works):
    """The finished-or-running (not dry-run) run folders under the work folders, oldest first: [(run.json, folder)]."""
    out = []
    for w in works:
        for f in glob.glob(os.path.join(w, "seed*", "run*", "run.json")):
            with open(f, encoding="utf-8") as fh:
                meta = json.load(fh)
            if not meta.get("dry_run"):
                out.append((meta, os.path.dirname(f)))
    return sorted(out, key=lambda x: (x[0]["started"], x[1]))


def read_run(d):
    """{edit id: {column: value}} from evaluate.py's per-category CSVs of one run folder, and the ids of rows whose
    length does not match the header (a step outside the per-metric guards failed; their values cannot be assigned)."""
    with open(os.path.join(d, "entries.json"), encoding="utf-8") as f:
        order = json.load(f)
    rows, bad = {}, []
    for name, ids in order.items():
        p = os.path.join(d, "outputs", f"{name}_evaluation_result_frame_stride{STRIDE}.csv")
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            table = [r for r in csv.reader(f) if r]
        if not table:
            continue
        head = table[0]
        for r in table[1:]:
            if len(r) != len(head) or not r[0].isdigit() or int(r[0]) >= len(ids):
                if r[0].isdigit() and int(r[0]) < len(ids):
                    bad.append(ids[int(r[0])])
                continue
            rows[ids[int(r[0])]] = {h.split("|", 1)[1]: v for h, v in zip(head[1:], r[1:])}
    return rows, bad


def build_layout(d, edits, run, seed, metrics, five_repo, data, cotracker_ckpt):
    """results/<method>/<video>/<save_dir>.mp4 links, edit_prompt/edit<k>_FiVE.json (the official entries of these
    edits), entries.json (file_id -> edit id per annotation file) and config.yaml.
    Returns (config, annotation files)."""
    from omegaconf import OmegaConf
    for e in edits:
        v = os.path.join(d, "results", METHOD, e["raw"]["video_name"])
        os.makedirs(v, exist_ok=True)
        os.symlink(output_path(run, e, seed), os.path.join(v, save_dir(e["raw"]) + ".mp4"))
    os.makedirs(os.path.join(d, "edit_prompt"))
    files, order = [], {}
    for k in sorted(FIVE_TYPES):
        sel = [e for e in edits if int(e["raw"]["editing_type_id"]) == k]
        if not sel:
            continue
        p = os.path.join(d, "edit_prompt", f"edit{k}_FiVE.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump([e["raw"] for e in sel], f, indent=1)
        files.append(p)
        order[f"edit{k}_FiVE"] = [e["id"] for e in sel]
    with open(os.path.join(d, "entries.json"), "w", encoding="utf-8") as f:
        json.dump(order, f, indent=1)
    cfg = OmegaConf.load(os.path.join(five_repo, "config.yaml"))
    cfg.root_tgt_video_folder = os.path.join(d, "results")
    cfg.cotracker_model_path = cotracker_ckpt
    cfg.IQA_PyTorch_model_path = None             # NIQE runs in-process (patch_official)
    cfg.src_image_folder = bench_dir("five", data) + "/"
    cfg.annotation_mapping_files = files
    cfg.metrics = metrics
    cfg.tgt_methods = [METHOD]
    cfg.result_path = os.path.join(d, "outputs", "evaluation_result.csv")
    cfg.evaluate_whole_table = False
    cfg.evaluate_source_video = False
    OmegaConf.save(cfg, os.path.join(d, "config.yaml"))
    return cfg, files


# ------------------------------------------------------------------ patches of the official code
def use_imageio_ffmpeg():
    """Put the ffmpeg binary of imageio-ffmpeg first on PATH (evaluate.py calls `ffmpeg` to decode the mp4 files)."""
    pins.private_ffmpeg_on_path()


def patch_official(five_repo, cotracker_code, times):
    """Import evaluate.py with the changes listed in the module docstring; `times` collects seconds per metric."""
    # metrics_calculator imports cotracker at import time (and only prints a line if that fails), so both folders go on
    # sys.path before any official module is imported
    for p in (cotracker_code, os.path.join(five_repo, "evaluation")):
        sys.path.insert(0, p)
    use_imageio_ffmpeg()
    import numpy as np
    import transformers

    orig_from_pretrained = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained.__func__

    def from_pretrained(cls, *a, **kw):
        if kw.get("attn_implementation") == "flash_attention_2":
            kw["attn_implementation"] = {"text_config": "sdpa", "vision_config": "eager"}
        return orig_from_pretrained(cls, *a, **kw)
    transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained = classmethod(from_pretrained)

    import metrics_calculator as MC
    if not hasattr(MC, "CoTrackerPredictor"):
        raise RuntimeError(f"CoTracker could not be imported from {cotracker_code}")
    pins.pin_qwen_vl(MC)                      # Qwen2.5-VL-7B weights and processor at the pinned revision
    orig_mfs = MC.MotionFidelityScore.calculate_MFS

    def calculate_MFS(self, original_video_path, edit_video_path, video_masks=None, dw8_after_video_vae=False):
        if video_masks is not None:
            video_masks = [m for m in video_masks if np.asarray(m).any()]
            if not video_masks:
                return "nan"
        return orig_mfs(self, original_video_path, edit_video_path, video_masks, dw8_after_video_vae)
    MC.MotionFidelityScore.calculate_MFS = calculate_MFS

    niqe = {}

    def calculate_NIQE(self, save_file, img_pred_path=None, img_gt_path=None, use_gpu=True):
        # = files/inference_iqa.py -m NIQE -t <frame> --save_file <save_file>; the mean is read back from save_file
        import pyiqa
        if "model" not in niqe:
            niqe["model"] = pyiqa.create_metric("niqe", metric_mode="FR", device=None)
        path = img_pred_path if img_pred_path is not None else img_gt_path
        score = niqe["model"](path, None).cpu().item()
        with open(save_file, "a", encoding="utf-8") as fh:
            csv.writer(fh).writerow([path, score])
        return "nan"
    MC.MetricsCalculator.calculate_NIQE = calculate_NIQE

    import evaluate as EV
    for mod, name in ((MC, "metrics_calculator.py"), (EV, "evaluate.py")):
        if os.path.realpath(mod.__file__) != os.path.realpath(os.path.join(five_repo, "evaluation", name)):
            raise RuntimeError(f"imported {mod.__file__} instead of FiVE-Bench's evaluation/{name}")
    orig_metric, orig_video_metric = EV.calculate_metric, EV.calculate_metric_video_level

    def calculate_metric(*a, **kw):
        t0 = time.time()
        try:
            return orig_metric(*a, **kw)
        except Exception as ex:  # noqa: BLE001
            print(f"[five_official] {a[1]} failed: {ex}; nan", flush=True)
            return "nan"
        finally:
            times[a[1]] = times.get(a[1], 0.0) + time.time() - t0

    def calculate_metric_video_level(mc, metric, *a, **kw):
        t0 = time.time()
        try:
            return orig_video_metric(mc, metric, *a, **kw)
        except Exception as ex:  # noqa: BLE001
            print(f"[five_official] {metric} failed: {ex}; nan", flush=True)
            return ("nan", "nan") if metric == "five_acc" else "nan"
        finally:
            times[metric] = times.get(metric, 0.0) + time.time() - t0
    EV.calculate_metric, EV.calculate_metric_video_level = calculate_metric, calculate_metric_video_level
    return EV


# ------------------------------------------------------------------ evaluation
def evaluate(ap, args):
    if not args.run:
        ap.error("--run is required (or use --merge)")
    if len(args.work) != 1:
        ap.error("give one --work folder for an evaluation (several only with --merge)")
    if not args.five_repo:
        ap.error("--five-repo is required: a clone of https://github.com/MinghanLi/FiVE-Bench")
    pins.check_files(args.five_repo, pins.FIVE_CODE_SHA256, f"FiVE-Bench evaluation code (commit {pins.FIVE_COMMIT})",
                     args.allow_other_code)
    if not os.path.exists(os.path.join(args.cotracker_code, "cotracker", "predictor.py")):
        ap.error(f"--cotracker-code {args.cotracker_code}: no cotracker/predictor.py (see the docstring)")
    pins.check_cotracker(args.cotracker_code, args.cotracker_ckpt, args.allow_other_code)
    if not os.path.isdir(args.run):
        ap.error(f"--run {args.run} is not a folder")
    edits = selection(ap, args)
    missing = {e["id"] for e in edits if not os.path.exists(output_path(args.run, e, args.seed))}
    if missing and not args.allow_missing:
        ap.error(f"{len(missing)} selected edits have no {args.run}/<id>/seed{args.seed}.mp4, "
                 f"e.g. {sorted(missing)[:5]} (--allow-missing evaluates the others)")
    edits = [e for e in edits if e["id"] not in missing]
    metrics = [m for m in METRICS if m in args.metrics]
    cols = columns_of(metrics)

    parent = os.path.join(args.work[0], f"seed{args.seed}")
    fp = {e["id"]: pins.sha256_file(output_path(args.run, e, args.seed)) for e in edits}
    done = {}
    for meta, d in run_dirs(args.work):
        if os.path.dirname(d) != parent:
            continue
        outs = meta.get("outputs", {})
        for i, rec in read_run(d)[0].items():
            if i in fp and outs.get(i) == fp[i]:          # only results of the same output file count
                done.setdefault(i, set()).update(c for c, v in rec.items()
                                                 if not (args.retry_nan and math.isnan(fnum(v))))
    todo = [e for e in edits if not set(cols) <= done.get(e["id"], set())]
    print(f"[five_official] {len(edits)} edits selected, {len(edits) - len(todo)} finished in earlier runs, "
          f"{len(todo)} to evaluate" + (f"; {len(missing)} without output" if missing else ""), flush=True)
    if not todo:
        return
    d = new_run_dir(parent)
    cfg, files = build_layout(d, todo, args.run, args.seed, metrics, args.five_repo, args.data, args.cotracker_ckpt)
    meta = dict(benchmark="five", seed=args.seed, run=args.run, metrics=metrics, ids=[e["id"] for e in todo],
                outputs={e["id"]: fp[e["id"]] for e in todo}, missing=sorted(missing), started=time.time(),
                dry_run=args.dry_run)
    with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    if args.dry_run:
        print(f"[five_official] dry run: layout in {d}", flush=True)
        return

    times = {}
    EV = patch_official(args.five_repo, args.cotracker_code, times)
    official_args = argparse.Namespace(
        frame_stride=STRIDE, annotation_mapping_files=files, metrics=metrics, src_image_folder=cfg.src_image_folder,
        tgt_methods=[METHOD], result_path=cfg.result_path, device="cuda",
        edit_category_list=[str(k) for k in FIVE_TYPES], evaluate_whole_table=False, evaluate_source_video=False,
        config_path=os.path.join(d, "config.yaml"))
    folders = {METHOD: (os.path.join(d, "results", METHOD) + "/", "")}
    os.chdir(d)
    print(f"[five_official] evaluating {len(todo)} edits in {d}", flush=True)
    t0 = time.time()
    EV.main(official_args, cfg, folders)        # the official entry point, without its command-line parsing
    meta.update(finished=time.time(), seconds=round(time.time() - t0, 1),
                seconds_per_metric={k: round(v, 1) for k, v in times.items()})
    with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"[five_official] done in {meta['seconds']:.0f} s; per edit: "
          + ", ".join(f"{k} {v / len(todo):.1f} s" for k, v in times.items()), flush=True)


# ------------------------------------------------------------------ merge
def merge(ap, args):
    edits = selection(ap, args)
    want = {e["id"]: e for e in edits}
    rows, bad = {}, {}
    runs = sorted({os.path.normpath(meta.get("run") or "") for meta, _ in run_dirs(args.work)})
    if len(runs) > 1 and not args.allow_mixed_runs:
        ap.error(f"the --work folders hold evaluations of {len(runs)} different run folders ({runs[:3]}); "
                 f"merge one run at a time or pass --allow-mixed-runs")
    for meta, d in run_dirs(args.work):
        got, b = read_run(d)
        for i, rec in got.items():
            rows.setdefault((i, meta["seed"]), {}).update(rec)
        for i in b:
            bad.setdefault((i, meta["seed"]), d)
    if not rows:
        ap.error(f"no results in {args.work}")
    unknown = sorted({i for i, _ in rows} - set(want))
    if unknown:
        print(f"[merge] {len(unknown)} result ids are not in the selection and are left out: {unknown[:10]}")
    out = args.out or os.path.join(args.work[0], "five_official.csv")
    cols = columns_of(METRICS)
    seeds = sorted({s for _, s in rows})
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "seed"] + cols)
        for s in seeds:
            for e in edits:
                if (e["id"], s) in rows:
                    rec = rows[(e["id"], s)]
                    w.writerow([e["id"], e["category"], s] + [rec.get(c, "") for c in cols])
    summary, lines = {}, []
    for s in seeds:
        per = {i: rec for (i, ss), rec in rows.items() if ss == s and i in want}
        summary[f"seed{s}"] = summarize(edits, per, cols)
        malformed = sorted(i for (i, ss) in bad if ss == s and (i not in per or not per[i]))
        summary[f"seed{s}"]["malformed_rows"] = malformed
        summary[f"seed{s}"]["not_in_selection"] = unknown
        lines += report(summary[f"seed{s}"], s, len(edits))
    stem = os.path.splitext(out)[0]
    with open(stem + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    with open(stem + "_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[merge] {out}, {stem}_summary.json, {stem}_summary.md")


def summarize(edits, rows, cols):
    """Official aggregation of one seed: per category mean (nan skipped) x scale, then the unweighted mean over the
    categories that have a value. Counts per column: present (a value, nan included), valid (not nan), expected."""
    per_cat, counts = {}, {c: dict(expected=0, present=0, valid=0) for c in cols}
    for cat in CATEGORIES:
        ids = [e["id"] for e in edits if e["category"] == cat]
        if not ids:
            continue
        per_cat[cat] = {"edits": len(ids), "evaluated": sum(i in rows for i in ids)}
        for c in cols:
            vals = [rows[i][c] for i in ids if i in rows and rows[i].get(c, "") != ""]
            valid = [v for v in map(fnum, vals) if not math.isnan(v)]
            counts[c]["expected"] += len(ids)
            counts[c]["present"] += len(vals)
            counts[c]["valid"] += len(valid)
            per_cat[cat][c] = sum(valid) / len(valid) * scale(c) if valid else math.nan
    overall = {}
    for c in cols:
        v = [per_cat[cat][c] for cat in per_cat if not math.isnan(per_cat[cat][c])]
        overall[c] = sum(v) / len(v) if v else math.nan
    missing = [e["id"] for e in edits if e["id"] not in rows]
    partial = [c for c in cols if counts[c]["present"] < counts[c]["expected"]]
    return dict(overall=overall, per_category=per_cat, counts=counts, partial_columns=partial, missing=missing)


def report(s, seed, n):
    cols = list(s["overall"])
    L = [f"# FiVE-Bench official evaluation, seed {seed}", "",
         f"{n - len(s['missing'])} of {n} edits evaluated. Category means x evaluate.py's scale factors, "
         "unweighted mean over the categories; FiVE-Acc is a fraction (x 100 in the FiVE paper).", "",
         "| metric | value | values (nan) of edits |", "|---|---|---|"]
    for c in cols:
        k = s["counts"][c]
        flag = " partial" if c in s["partial_columns"] else ""
        L.append(f"| {c} | {s['overall'][c]:.4f} | {k['valid']} ({k['present'] - k['valid']}) of "
                 f"{k['expected']}{flag} |")
    L += ["", "| category | edits | evaluated | " + " | ".join(cols) + " |", "|---" * (len(cols) + 3) + "|"]
    for cat, d in s["per_category"].items():
        L.append(f"| {cat} | {d['edits']} | {d['evaluated']} | " + " | ".join(f"{d[c]:.4f}" for c in cols) + " |")
    if s["missing"]:
        L += ["", f"Edits without results ({len(s['missing'])}): " + ", ".join(s["missing"][:20])
              + (" ..." if len(s["missing"]) > 20 else "")]
    if s["malformed_rows"]:
        L += ["", "Rows whose length did not match the header (not used): " + ", ".join(s["malformed_rows"])]
    return L + [""]


# ------------------------------------------------------------------ command line
def selection(ap, args):
    """The selected FiVE-Bench edits (validated before any model is loaded)."""
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        ap.error(f"--shard must be in [0, --num-shards); got {args.shard} of {args.num_shards}")
    if args.limit < 0 or args.seed < 0:
        ap.error("--limit and --seed must be non-negative")
    try:
        edits = select(load("five", args.data), args.only, args.shard, args.num_shards)
    except (FileNotFoundError, KeyError, ValueError) as ex:
        ap.error(str(ex))
    return edits[:args.limit] if args.limit else edits


def parse_args(argv=None):
    hub = torch_hub_dir()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--run", help="run folder: <run>/<edit id>/seed<k>.mp4")
    ap.add_argument("--work", nargs="+", required=True,
                    help="work folder (an evaluation takes one; --merge reads one or more)")
    ap.add_argument("--data", default=None, help="folder of the benchmark downloads (default: $ULTRAEDIT_VIDEO_BENCH, "
                    "else ./video_benchmarks), as for run_ultraedit.py")
    ap.add_argument("--five-repo", "--five_repo", dest="five_repo", help="clone of github.com/MinghanLi/FiVE-Bench")
    ap.add_argument("--cotracker-code", "--cotracker_code", dest="cotracker_code",
                    default=pins.default_cotracker_code(),
                    help="CoTracker torch.hub code folder at the pinned commit (default: %(default)s)")
    ap.add_argument("--cotracker-ckpt", "--cotracker_ckpt", dest="cotracker_ckpt",
                    default=os.path.join(hub, "checkpoints", "scaled_offline.pth"),
                    help="CoTracker3 offline checkpoint (default: %(default)s)")
    ap.add_argument("--metrics", nargs="+", default=METRICS, choices=METRICS, metavar="METRIC",
                    help="default: all of " + ", ".join(METRICS))
    ap.add_argument("--seed", type=int, default=0, help="evaluate seed<k>.mp4 (default 0, the protocol seed)")
    ap.add_argument("--only", nargs="+", metavar="ID", help="edit ids to use (default: all)")
    ap.add_argument("--shard", type=int, default=0, help="use every --num-shards-th source clip, starting at this one")
    ap.add_argument("--num-shards", "--num_shards", dest="num_shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N selected edits (smoke tests)")
    ap.add_argument("--allow-missing", "--allow_missing", dest="allow_missing", action="store_true",
                    help="evaluate the edits that have an output and list the others")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true",
                    help="build the work-folder layout and exit")
    ap.add_argument("--allow-other-code", "--allow_other_code", dest="allow_other_code", action="store_true",
                    help="run even if the official code, CoTracker or its checkpoint differ from the pinned versions")
    ap.add_argument("--retry-nan", "--retry_nan", dest="retry_nan", action="store_true",
                    help="evaluate again the metrics that came out nan in earlier runs")
    ap.add_argument("--merge", action="store_true", help="merge the results in the --work folders")
    ap.add_argument("--allow-mixed-runs", "--allow_mixed_runs", dest="allow_mixed_runs", action="store_true",
                    help="--merge: accept work folders that evaluated different run folders")
    ap.add_argument("--out", default=None, help="merged per-edit CSV (default: <first --work>/five_official.csv)")
    args = ap.parse_args(argv)
    for k in ("run", "data", "five_repo", "cotracker_code", "cotracker_ckpt", "out"):
        if getattr(args, k):
            setattr(args, k, os.path.abspath(getattr(args, k)))
    args.work = [os.path.abspath(w) for w in args.work]
    return ap, args


def main(argv=None):
    ap, args = parse_args(argv)
    if args.merge:
        merge(ap, args)
    else:
        evaluate(ap, args)


if __name__ == "__main__":
    main()
