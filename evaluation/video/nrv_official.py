#!/usr/bin/env python
"""NRVBench official evaluation of a run folder (NRVE-Acc with a Qwen2.5-VL judge, and the conventional metrics).

    python evaluation/video/nrv_official.py --run runs/nrvbench --work eval/nrv --nrv-code NRVBench-eval --judge 7B \
        --conventional
    HIP_VISIBLE_DEVICES=0,1 python evaluation/video/nrv_official.py --run runs/nrvbench --work eval/nrv \
        --nrv-code NRVBench-eval --judge 32B --shard 0 --num-shards 4
    python evaluation/video/nrv_official.py --merge --work eval/nrv --out results/nrv_official.csv

Scores <run>/<edit id>/seed<k>.mp4 (the layout of run_ultraedit.py) with NRVBench's own evaluation code, the folder with
evaluate_NR_V1.py, metrics_calculator_NR_V0.py and config_template.yaml from the benchmark's review release,
https://anonymous.4open.science/r/NRVBench-755D (--nrv-code; nothing in it is modified or written to). These files, the
CoTracker3 code and its checkpoint are checked against pinned hashes (pins.py) before anything is imported; a
difference stops the run unless --allow-other-code is given. The script builds the folder layout evaluate_NR_V1.py expects in the work
folder (an empty <save_dir>/ per edit with a link <save_dir>.mp4 next to it, which evaluate_NR_V1.py decodes with ffmpeg
itself; the annotation files of the selected edits; a config.yaml) and calls its main() in-process with these changes,
none of which changes a score:
  - the Qwen2.5-VL judge runs with SDPA in the language model and, in the vision tower, SDPA on contiguous q / k / v
    instead of flash_attention_2 (flash-attn is not needed; plain SDPA in the vision tower is wrong on ROCm, eager
    attention runs out of memory on the optical-flow images); the model is spread over the visible GPUs as the official
    code does (device_map="auto"): 7B needs one 64 GB GPU, 32B two, 72B four;
  - the three judge scores are computed once per edit: phys_dyn_top_tier asks the same three questions again, and the
    greedy answers to the same input are reused;
  - CoTracker3 (motion fidelity) is imported from its torch.hub code folder (--cotracker-code) with the checkpoint
    --cotracker-ckpt. Both defaults are where
        python -c "import torch; torch.hub.load('facebookresearch/co-tracker', 'cotracker3_offline')"
    puts them ($TORCH_HOME/hub/facebookresearch_co-tracker_82e02e8.../ and $TORCH_HOME/hub/checkpoints/scaled_offline.pth);
  - ffmpeg is the binary of the imageio-ffmpeg package (linked from a new private temporary folder put first on PATH);
  - the Qwen2.5-VL judge and its processor load at the pinned revisions (pins.py);
  - NIQE runs in-process with one cached pyiqa model and writes the same per-frame file (the official code starts a
    Python process per frame for FiVE-Bench's files/inference_iqa.py, which computes the same pyiqa NIQE);
  - motion fidelity in the edit part is nan when a mask frame is empty (the official code fails there and leaves the
    value out).
The judge metrics (phys_dyn_deformation, temporal_coherence_qa, instruction_qa, phys_dyn_top_tier) are always
computed; --conventional adds the judge-independent metrics (structure distance, PSNR / LPIPS / MSE / SSIM of the
unedited part, CLIP scores, NIQE, motion fidelity), which are needed once, not per judge.

Work folder: every call makes <work>/<judge>/seed<k>/run<j>/ (results/, edit_prompt/, entries.json, config.yaml,
run.json and evaluate_NR_V1.py's CSVs in outputs/). run.json records the run folder and the SHA-256 of every evaluated
mp4. An edit that an earlier run in <work>/<judge>/seed<k> finished is skipped only if its output file is unchanged, so a
call can be stopped and resumed, shards can share one work folder, and a rerun output is evaluated again (--retry-nan
also redoes metrics that came out nan). --dry-run builds the layout and exits.

--merge reads every run in the --work folders (a later run wins; runs of different --run folders are refused unless
--allow-mixed-runs is given), writes the per-edit CSV (--out; columns id, category,
seed, one column per judge metric and judge, e.g. instruction_qa@7B, and the conventional metrics) and
<out stem>_summary.json / .md with the official aggregation: the mean over the edits of each category (nan skipped)
times evaluate_NR_V1.py's scale factors, then the unweighted mean over the 6 categories. Per judge:
NRVE-Acc = 20 x phys_dyn_top_tier (the per-edit geometric mean of the three scores), S_phy = 20 x phys_dyn_deformation,
S_temp = 20 x temporal_coherence_qa, S_instr = 100 x instruction_qa, and their mean over the judges present.
Conventional: structure distance and LPIPS x 1e3, MSE x 1e4, SSIM and motion fidelity x 1e2. Columns with fewer values
than edits are flagged as partial, and edits without results are listed.

Requirements: the packages of NRVBench's evaluation (torch, torchvision, transformers, accelerate, qwen-vl-utils,
torchmetrics, omegaconf, decord, einops, opencv-python, imageio) plus pyiqa and imageio-ffmpeg. Models load on first
use: Qwen/Qwen2.5-VL-{7B,32B,72B}-Instruct and openai/clip-vit-large-patch14 (Hugging Face), DINO ViT-B/8 (torch.hub
facebookresearch/dino), the LPIPS SqueezeNet weights, CoTracker3 and pyiqa's NIQE parameters.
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
from evaluation.video.benchmarks import NRV_TYPES, bench_dir, load, output_path, select  # noqa: E402

JUDGES = {"7B": "Qwen/Qwen2.5-VL-7B-Instruct", "32B": "Qwen/Qwen2.5-VL-32B-Instruct",
          "72B": "Qwen/Qwen2.5-VL-72B-Instruct"}
GPUS = {"7B": 1, "32B": 2, "72B": 4}           # 64 GB GPUs for the bf16 judge and the other metric models
JUDGE_METRICS = ["phys_dyn_deformation", "temporal_coherence_qa", "instruction_qa", "phys_dyn_top_tier"]
CONVENTIONAL = ["structure_distance", "psnr_unedit_part", "lpips_unedit_part", "mse_unedit_part", "ssim_unedit_part",
                "clip_similarity_source_image", "clip_similarity_target_image",
                "clip_similarity_target_image_edit_part", "niqe_target_image", "motion_fidelity_score",
                "motion_fidelity_score_edit_part"]
SCORES = [("NRVE-Acc", "phys_dyn_top_tier"), ("S_phy", "phys_dyn_deformation"), ("S_temp", "temporal_coherence_qa"),
          ("S_instr", "instruction_qa")]
CATEGORIES = [NRV_TYPES[k] for k in sorted(NRV_TYPES)]
METHOD = "ultraedit"            # method key in evaluate_NR_V1.py's tables
STRIDE = 4                      # evaluate_NR_V1.py's frame stride


def torch_hub_dir():
    """torch.hub's cache folder without importing torch: $TORCH_HOME/hub, else ~/.cache/torch/hub."""
    home = os.environ.get("TORCH_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME", "~/.cache"), "torch")
    return os.path.join(os.path.expanduser(home), "hub")


def scale(metric, v):
    """evaluate_NR_V1.py's post_scale."""
    if "structure_distance" in metric or "lpips_" in metric:
        return v * 1000
    if "mse_" in metric:
        return v * 10000
    if "ssim_" in metric or "motion_fidelity_score" in metric:
        return v * 100
    if metric in ("phys_dyn_deformation", "temporal_coherence_qa", "phys_dyn_top_tier"):
        return v * 20
    if metric == "instruction_qa":
        return v * 100
    return v


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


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
    """The (not dry-run) run folders under the work folders, oldest first: [(run.json, folder)]."""
    out = []
    for w in works:
        for f in glob.glob(os.path.join(w, "*", "seed*", "run*", "run.json")):
            with open(f, encoding="utf-8") as fh:
                meta = json.load(fh)
            if not meta.get("dry_run"):
                out.append((meta, os.path.dirname(f)))
    return sorted(out, key=lambda x: (x[0]["started"], x[1]))


def read_run(d):
    """{edit id: {metric: value}} from evaluate_NR_V1.py's per-category CSVs (file_id, method, metric, value) of one
    run folder. A metric that failed has no row."""
    with open(os.path.join(d, "entries.json"), encoding="utf-8") as f:
        order = json.load(f)
    rows = {}
    for name, ids in order.items():
        p = os.path.join(d, "outputs", f"{name}_evaluation_result_frame_stride{STRIDE}.csv")
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            table = list(csv.reader(f))
        for r in table[1:]:
            if len(r) != 4 or not r[0].isdigit() or int(r[0]) >= len(ids):
                continue
            rows.setdefault(ids[int(r[0])], {})[r[2]] = r[3]
    return rows


def build_layout(d, edits, run, seed, metrics, judge, nrv_code, data, cotracker_ckpt):
    """results/<method>/<video>/<save_dir>/ (empty) + <save_dir>.mp4 link, edit_prompt/edit<k>_NR_v1.json (the
    official entries of these edits), entries.json (file_id -> edit id per annotation file) and config.yaml.
    Returns (config, annotation files)."""
    from omegaconf import OmegaConf
    for e in edits:
        sd = os.path.join(d, "results", METHOD, e["raw"]["video_name"], e["raw"]["save_dir"])
        os.makedirs(sd)                 # resolve_target_subdir needs the folder; evaluate_NR_V1 decodes the mp4 into it
        os.symlink(output_path(run, e, seed), sd + ".mp4")
    os.makedirs(os.path.join(d, "edit_prompt"))
    files, order = [], {}
    for k in sorted(NRV_TYPES):
        sel = [e for e in edits if int(e["raw"]["editing_type_id"]) == k]
        if not sel:
            continue
        p = os.path.join(d, "edit_prompt", f"edit{k}_NR_v1.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump([e["raw"] for e in sel], f, indent=1, ensure_ascii=False)
        files.append(p)
        order[f"edit{k}_NR_v1"] = [e["id"] for e in sel]
    with open(os.path.join(d, "entries.json"), "w", encoding="utf-8") as f:
        json.dump(order, f, indent=1)
    cfg = OmegaConf.load(os.path.join(nrv_code, "config_template.yaml"))
    cfg.root_tgt_video_folder = os.path.join(d, "results")
    cfg.cotracker_model_path = cotracker_ckpt
    cfg.IQA_PyTorch_model_path = None             # NIQE runs in-process (patch_official)
    cfg.vlm_backend = "qwen"
    cfg.nr_edit_acc_vlm_num_frames = 4
    cfg.nr_edit_acc_vlm_model_id = JUDGES[judge]
    cfg.src_image_folder = bench_dir("nrvbench", data) + "/"
    cfg.frame_stride = STRIDE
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
    """Put the ffmpeg binary of imageio-ffmpeg first on PATH (evaluate_NR_V1 calls `ffmpeg` to decode the mp4 files)."""
    pins.private_ffmpeg_on_path()


def register_sdpa_contig():
    """Register the attention implementation "sdpa_contig": transformers' SDPA on contiguous q / k / v.
    torch's ROCm SDPA is silently wrong when k and v have different strides, which is the case in the Qwen2.5-VL vision
    tower (k is contiguous after RoPE, v is a view); with contiguous inputs it equals eager attention at O(N) memory."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def sdpa_contig(module, q, k, v, *a, **kw):
        return sdpa_attention_forward(module, q.contiguous(), k.contiguous(), v.contiguous(), *a, **kw)
    AttentionInterface.register("sdpa_contig", sdpa_contig)
    return {"text_config": "sdpa", "vision_config": "sdpa_contig"}


def patch_official(nrv_code, cotracker_code, times):
    """Import evaluate_NR_V1.py with the changes listed in the module docstring; `times` collects seconds per metric."""
    # metrics_calculator_NR_V0 imports cotracker at import time (and only prints a line if that fails), so both folders
    # go on sys.path before any official module is imported
    for p in (cotracker_code, nrv_code):
        sys.path.insert(0, p)
    use_imageio_ffmpeg()
    import numpy as np
    import transformers

    attn = register_sdpa_contig()
    orig_from_pretrained = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained.__func__

    def from_pretrained(cls, *a, **kw):
        if kw.get("attn_implementation") == "flash_attention_2":
            kw["attn_implementation"] = attn
        return orig_from_pretrained(cls, *a, **kw)
    transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained = classmethod(from_pretrained)

    import metrics_calculator_NR_V0 as MC
    if not hasattr(MC, "CoTrackerPredictor"):
        raise RuntimeError(f"CoTracker could not be imported from {cotracker_code}")
    pins.pin_qwen_vl(MC)                      # the Qwen2.5-VL judge and its processor at the pinned revisions
    orig_mfs = MC.MotionFidelityScore.calculate_MFS

    def calculate_MFS(self, original_video_path, edit_video_path, video_masks=None, dw8_after_video_vae=False):
        if video_masks is not None and any(not np.asarray(m).any() for m in video_masks):
            return "nan"
        return orig_mfs(self, original_video_path, edit_video_path, video_masks, dw8_after_video_vae)
    MC.MotionFidelityScore.calculate_MFS = calculate_MFS

    niqe = {}

    def calculate_NIQE(self, save_file, img_pred_path=None, img_gt_path=None, use_gpu=True):
        # = inference_iqa.py -m NIQE -t <frame> --save_file <save_file>; the mean is read back from save_file
        import pyiqa
        if "model" not in niqe:
            niqe["model"] = pyiqa.create_metric("niqe", metric_mode="FR", device=None)
        path = img_pred_path if img_pred_path is not None else img_gt_path
        score = niqe["model"](path, None).cpu().item()
        with open(save_file, "a", encoding="utf-8") as fh:
            csv.writer(fh).writerow([path, score])
        return "nan"
    MC.MetricsCalculator.calculate_NIQE = calculate_NIQE

    memo = {}
    for name in ("calculate_phys_dyn_deformation", "calculate_temporal_coherence_qa", "calculate_instruction_qa"):
        f0 = getattr(MC.MetricsCalculator, name)

        def once(self, cfg, video_path, roi_mask=None, _f=f0, _n=name):
            key = (_n, video_path, json.dumps(cfg, sort_keys=True, default=str))
            if key not in memo:
                memo[key] = _f(self, cfg, video_path, roi_mask=roi_mask)
            return memo[key]
        setattr(MC.MetricsCalculator, name, once)

    import evaluate_NR_V1 as EV
    for mod, name in ((MC, "metrics_calculator_NR_V0.py"), (EV, "evaluate_NR_V1.py")):
        if os.path.realpath(mod.__file__) != os.path.realpath(os.path.join(nrv_code, name)):
            raise RuntimeError(f"imported {mod.__file__} instead of {os.path.join(nrv_code, name)}")
    orig_metric, orig_video_metric = EV.calculate_metric, EV.calculate_metric_video_level

    def calculate_metric(*a, **kw):
        t0 = time.time()
        try:
            return orig_metric(*a, **kw)
        finally:
            times[a[1]] = times.get(a[1], 0.0) + time.time() - t0

    def calculate_metric_video_level(mc, metric, *a, **kw):
        t0 = time.time()
        try:
            return orig_video_metric(mc, metric, *a, **kw)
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
    if not args.nrv_code:
        ap.error("--nrv-code is required: the folder with NRVBench's evaluate_NR_V1.py")
    pins.check_files(args.nrv_code, pins.NRV_CODE_SHA256, f"NRVBench evaluation code ({pins.NRV_CODE_URL})",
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
    metrics = JUDGE_METRICS + (CONVENTIONAL if args.conventional else [])

    parent = os.path.join(args.work[0], args.judge, f"seed{args.seed}")
    fp = {e["id"]: pins.sha256_file(output_path(args.run, e, args.seed)) for e in edits}
    done = {}
    for meta, d in run_dirs(args.work):
        if os.path.dirname(d) != parent:
            continue
        outs = meta.get("outputs", {})
        for i, rec in read_run(d).items():
            if i in fp and outs.get(i) == fp[i]:          # only results of the same output file count
                done.setdefault(i, set()).update(m for m, v in rec.items()
                                                 if not (args.retry_nan and math.isnan(fnum(v))))
    todo = [e for e in edits if not set(metrics) <= done.get(e["id"], set())]
    print(f"[nrv_official] judge {args.judge}: {len(edits)} edits selected, {len(edits) - len(todo)} finished in "
          f"earlier runs, {len(todo)} to evaluate" + (f"; {len(missing)} without output" if missing else ""),
          flush=True)
    if not todo:
        return
    if not args.dry_run:
        import torch
        n = torch.cuda.device_count()
        if n < GPUS[args.judge]:
            print(f"[nrv_official] warning: {n} visible GPU(s); Qwen2.5-VL-{args.judge} in bf16 and the other metric "
                  f"models fit on {GPUS[args.judge]} GPU(s) of 64 GB (device_map='auto' uses all visible GPUs)",
                  flush=True)
    d = new_run_dir(parent)
    cfg, files = build_layout(d, todo, args.run, args.seed, metrics, args.judge, args.nrv_code, args.data,
                              args.cotracker_ckpt)
    meta = dict(benchmark="nrvbench", judge=args.judge, seed=args.seed, run=args.run, metrics=metrics,
                ids=[e["id"] for e in todo], outputs={e["id"]: fp[e["id"]] for e in todo}, missing=sorted(missing),
                started=time.time(), dry_run=args.dry_run)
    with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    if args.dry_run:
        print(f"[nrv_official] dry run: layout in {d}", flush=True)
        return

    times = {}
    EV = patch_official(args.nrv_code, args.cotracker_code, times)
    official_args = argparse.Namespace(
        frame_stride=STRIDE, annotation_mapping_files=files, metrics=metrics, src_image_folder=cfg.src_image_folder,
        tgt_methods=[METHOD], result_path=cfg.result_path, device="cuda",
        edit_category_list=[str(k) for k in NRV_TYPES], evaluate_whole_table=False, evaluate_source_video=False,
        config_path=os.path.join(d, "config.yaml"))
    folders = {METHOD: (os.path.join(d, "results", METHOD), "")}
    os.chdir(d)
    print(f"[nrv_official] evaluating {len(todo)} edits in {d}", flush=True)
    t0 = time.time()
    EV.main(official_args, cfg, folders)        # the official entry point, without its command-line parsing
    meta.update(finished=time.time(), seconds=round(time.time() - t0, 1),
                seconds_per_metric={k: round(v, 1) for k, v in times.items()})
    with open(os.path.join(d, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"[nrv_official] done in {meta['seconds']:.0f} s; per edit: "
          + ", ".join(f"{k} {v / len(todo):.1f} s" for k, v in times.items()), flush=True)


# ------------------------------------------------------------------ merge
def merge(ap, args):
    edits = selection(ap, args)
    want = {e["id"] for e in edits}
    rows = {}
    runs = sorted({os.path.normpath(meta.get("run") or "") for meta, _ in run_dirs(args.work)})
    if len(runs) > 1 and not args.allow_mixed_runs:
        ap.error(f"the --work folders hold evaluations of {len(runs)} different run folders ({runs[:3]}); "
                 f"merge one run at a time or pass --allow-mixed-runs")
    for meta, d in run_dirs(args.work):
        for i, rec in read_run(d).items():
            r = rows.setdefault((i, meta["seed"]), {})
            for metric, v in rec.items():
                r[metric if metric in CONVENTIONAL else f"{metric}@{meta['judge']}"] = v
    if not rows:
        ap.error(f"no results in {args.work}")
    unknown = sorted({i for i, _ in rows} - want)
    if unknown:
        print(f"[merge] {len(unknown)} result ids are not in the selection and are left out: {unknown[:10]}")
    judges = [j for j in JUDGES if any(f"phys_dyn_top_tier@{j}" in r for r in rows.values())]
    cols = [f"{m}@{j}" for j in judges for m in JUDGE_METRICS] + CONVENTIONAL
    out = args.out or os.path.join(args.work[0], "nrv_official.csv")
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
        summary[f"seed{s}"] = summarize(edits, per, cols, judges)
        summary[f"seed{s}"]["not_in_selection"] = unknown
        lines += report(summary[f"seed{s}"], s, len(edits), judges)
    stem = os.path.splitext(out)[0]
    with open(stem + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    with open(stem + "_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[merge] {out}, {stem}_summary.json, {stem}_summary.md")


def summarize(edits, rows, cols, judges):
    """Official aggregation of one seed: per category mean (nan skipped) x scale, then the unweighted mean over the
    categories that have a value; the judge scores per judge and their mean over the judges present. Counts per column:
    present (a value, nan included), valid (not nan), expected."""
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
            per_cat[cat][c] = scale(c.split("@")[0], sum(valid) / len(valid)) if valid else math.nan
    overall = {}
    for c in cols:
        v = [per_cat[cat][c] for cat in per_cat if not math.isnan(per_cat[cat][c])]
        overall[c] = sum(v) / len(v) if v else math.nan
    scores = {}
    for name, metric in SCORES:
        per_judge = {j: overall[f"{metric}@{j}"] for j in judges}
        v = [x for x in per_judge.values() if not math.isnan(x)]
        scores[name] = dict(per_judge, mean=sum(v) / len(v) if v else math.nan)
    missing = [e["id"] for e in edits if e["id"] not in rows]
    partial = [c for c in cols if counts[c]["present"] < counts[c]["expected"]]
    return dict(scores=scores, overall=overall, per_category=per_cat, counts=counts, partial_columns=partial,
                missing=missing)


def report(s, seed, n, judges):
    L = [f"# NRVBench official evaluation, seed {seed}", "",
         f"{n - len(s['missing'])} of {n} edits evaluated. Category means x evaluate_NR_V1.py's scale factors, "
         "unweighted mean over the categories.", ""]
    if judges:
        L += ["| score | " + " | ".join(f"Qwen2.5-VL-{j}" for j in judges) + " | mean |",
              "|---" * (len(judges) + 2) + "|"]
        for name, metric in SCORES:
            sc = s["scores"][name]
            L.append(f"| {name} | " + " | ".join(
                f"{sc[j]:.2f}" + (" (partial)" if f"{metric}@{j}" in s["partial_columns"] else "") for j in judges)
                + f" | {sc['mean']:.2f} |")
        L.append("")
    cols = list(s["overall"])
    L += ["| metric | value | values (nan) of edits |", "|---|---|---|"]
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
    return L + [""]


# ------------------------------------------------------------------ command line
def selection(ap, args):
    """The selected NRVBench edits (validated before any model is loaded)."""
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        ap.error(f"--shard must be in [0, --num-shards); got {args.shard} of {args.num_shards}")
    if args.limit < 0 or args.seed < 0:
        ap.error("--limit and --seed must be non-negative")
    try:
        edits = select(load("nrvbench", args.data), args.only, args.shard, args.num_shards)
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
    ap.add_argument("--judge", default="7B", choices=list(JUDGES), help="Qwen2.5-VL judge (default 7B)")
    ap.add_argument("--conventional", action="store_true", help="also compute the judge-independent metrics")
    ap.add_argument("--nrv-code", "--nrv_code", dest="nrv_code",
                    help="folder with NRVBench's evaluate_NR_V1.py, metrics_calculator_NR_V0.py, config_template.yaml")
    ap.add_argument("--cotracker-code", "--cotracker_code", dest="cotracker_code",
                    default=pins.default_cotracker_code(),
                    help="CoTracker torch.hub code folder at the pinned commit (default: %(default)s)")
    ap.add_argument("--cotracker-ckpt", "--cotracker_ckpt", dest="cotracker_ckpt",
                    default=os.path.join(hub, "checkpoints", "scaled_offline.pth"),
                    help="CoTracker3 offline checkpoint (default: %(default)s)")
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
    ap.add_argument("--out", default=None, help="merged per-edit CSV (default: <first --work>/nrv_official.csv)")
    args = ap.parse_args(argv)
    for k in ("run", "data", "nrv_code", "cotracker_code", "cotracker_ckpt", "out"):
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
