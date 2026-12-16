# Video evaluation: FiVE-Bench, NRVBench, IVEBench motion

This folder evaluates the UltraEdit video editor (Wan2.1-T2V-1.3B, `ultraedit.video`) on the three benchmarks of the
paper's video table:

| benchmark | edits | runs | columns |
|---|---|---|---|
| FiVE-Bench | 419 (100 videos, 6 edit types) | seed 0 | FiVE-Acc (%), GPT-5.5 (%), Opus 5 (%), CLIP<sub>e</sub> (×100), BG (dB) |
| NRVBench | 180 (6 physical categories) | seed 0 | NRVE-Acc, GPT-5.5 (%), Opus 5 (%), S<sub>instr</sub> (0-100), BG (dB) |
| IVEBench motion | 59 short subject-motion entries | seeds 0, 1, 2 | AS (%), GPT-5.5 (%), Opus 5 (%), IF (1-4), BG (dB) |

The editor runs at its paper settings (832 × 480, 16 steps, classifier-free guidance 5, scaling back once):
76 network evaluations per edit (38 guided calls), about 2.5 minutes per 41-frame edit on one AMD MI250X GCD.

## Files

| file | what it does |
|---|---|
| `benchmarks.py` | benchmark loaders: download from Hugging Face, the edits (prompts, subject phrases, questions), source clips converted as in the paper's runs, benchmark masks |
| `data/ivebench_motion.yaml` | the 59 IVEBench entries: video file and SHA-256, 41-frame window, crop, rewritten prompts, IVEBench's instruction, motion question and options |
| `data/nrvbench_subjects.json` | subject phrases of the NRVBench prompts (NRVBench's own object fields describe actions) |
| `run_ultraedit.py` | edits every benchmark entry (`<out>/<edit id>/seed<k>.mp4` + `.json`), resumable, `--shard i --num-shards n` |
| `five_official.py` | FiVE-Bench's official evaluation (`evaluate.py`): FiVE-Acc (Qwen2.5-VL-7B), CLIP scores, background PSNR / LPIPS / SSIM, structure distance, NIQE, motion fidelity |
| `nrv_official.py` | NRVBench's official evaluation (`evaluate_NR_V1.py`): NRVE-Acc and its parts S<sub>phy</sub>, S<sub>temp</sub>, S<sub>instr</sub> per Qwen2.5-VL judge (7B, 32B, 72B), conventional metrics |
| `action_success.py` | action success (AS): Qwen3-VL-32B on the whole clip, a yes/no question and a two-way choice of motion phrases |
| `vefx_reward.py` | VEFX-Reward-32B instruction following (IF), through the official VEFX-Bench code |
| `background.py` | background PSNR outside the tracked subject (Grounding DINO + SAM 2.1), the source's and the output's |
| `api_judge.py` | GPT-5.5 / Opus 5 edit-success judge (8 frames of the source and of the output); `import` converts stored judgments |
| `summarize.py` | the table: official aggregations, judge rates, BG gated by edit success |

## Setup

Two environments: generation uses the video editor's (`env/requirements/video.txt`), the metrics use
`env/requirements/eval_video.txt` (see `env/requirements/eval_video.md` for the order of the installs).
The metrics also need the benchmarks' own evaluation code, passed by path:

```bash
git clone https://github.com/MinghanLi/FiVE-Bench && git -C FiVE-Bench checkout dd675bd
git clone https://github.com/Visko-Platform/VEFX-Bench && git -C VEFX-Bench checkout a824377
# NRVBench: its evaluation code (evaluate_NR_V1.py, metrics_calculator_NR_V0.py, config_template.yaml) in one folder,
#   from https://anonymous.4open.science/r/NRVBench-755D (nrv_official.py checks the files' SHA-256)
python -c "import torch; torch.hub.load('facebookresearch/co-tracker:82e02e8029753ad4ef13cf06be7f4fc5facdda4d', 'cotracker3_offline')"   # CoTracker3
```

Models (Hugging Face, downloaded on first use): Qwen/Qwen2.5-VL-7B-Instruct, -32B-Instruct, -72B-Instruct;
Qwen/Qwen3-VL-32B-Instruct; viskoplatform/VEFX-Reward-32B; IDEA-Research/grounding-dino-base;
facebook/sam2.1-hiera-large; openai/clip-vit-large-patch14. GPU memory: the 7B judge, tracking and FiVE's evaluation
fit in one 64 GB GPU; Qwen2.5-VL-32B, Qwen3-VL-32B and VEFX-Reward-32B need two (bf16, spread with
`device_map="auto"` over the visible GPUs); Qwen2.5-VL-72B needs four.

## Run

```bash
export ULTRAEDIT_VIDEO_BENCH=$PWD/video_benchmarks          # benchmark downloads and converted clips
B=five                                                      # five | nrvbench | ivebench
python evaluation/video/run_ultraedit.py --benchmark $B --download --out runs/$B
#   several GPUs: CUDA_VISIBLE_DEVICES=k ... --shard k --num-shards n (shards are whole source clips)

# FiVE-Bench
python evaluation/video/five_official.py --run runs/five --work eval/five --five-repo FiVE-Bench
python evaluation/video/five_official.py --merge --work eval/five --out results/five_official.csv
# NRVBench: one call per judge (7B adds the judge-independent metrics once)
python evaluation/video/nrv_official.py --run runs/nrvbench --work eval/nrv --nrv-code NRVBench-eval --judge 7B --conventional
python evaluation/video/nrv_official.py --run runs/nrvbench --work eval/nrv --nrv-code NRVBench-eval --judge 32B
python evaluation/video/nrv_official.py --run runs/nrvbench --work eval/nrv --nrv-code NRVBench-eval --judge 72B
python evaluation/video/nrv_official.py --merge --work eval/nrv --out results/nrv_official.csv
# IVEBench motion
python evaluation/video/action_success.py --benchmark ivebench --run runs/ivebench --out results/ivebench_as.csv
python evaluation/video/vefx_reward.py --benchmark ivebench --run runs/ivebench --vefx-repo VEFX-Bench \
    --out results/ivebench_vefx.csv
# background PSNR, all three
python evaluation/video/background.py --benchmark $B --run runs/$B --out results/${B}_bg.csv
# API judges (paid calls; keys from OPENAI_API_KEY / ANTHROPIC_API_KEY; OPUS_MODEL = your provider's model id of Opus 5)
python evaluation/video/api_judge.py judge --benchmark $B --run runs/$B --provider openai --model gpt-5.5 --out results/judge
python evaluation/video/api_judge.py judge --benchmark $B --run runs/$B --provider anthropic --model "$OPUS_MODEL" \
    --out results/judge
# the table
python evaluation/video/summarize.py --five-official results/five_official.csv --nrv-official results/nrv_official.csv \
    --background results/five_bg.csv results/nrvbench_bg.csv results/ivebench_bg.csv \
    --action-success results/ivebench_as.csv --vefx results/ivebench_vefx.csv \
    --judges results/judge/openai__gpt-5.5.jsonl results/judge/anthropic__${OPUS_MODEL}.jsonl --out results/video_table.md
```

Every metric script takes `--only ID ...` and `--shard i --num-shards n` (except the API judge, which runs one process
per result file and parallelizes with `--workers`); `background.py` merges shard CSVs with `--merge`. Scripts resume:
finished results are kept, and a result is reused only for the same output file (its SHA-256 is recorded), so
evaluating a rerun into the same work folder recomputes the changed outputs; `--retry-nan` (official evaluations)
recomputes metrics that came out nan, and `--merge` refuses work folders that evaluated different run folders unless
`--allow-mixed-runs` is given. `run_ultraedit.py` resumes by default (`--overwrite` reruns finished outputs). Seeds: the official evaluations take
one `--seed k` per call (default 0); the other scripts take `--seeds` (default: the benchmark's protocol seeds).
The paper's GPT-5.5 and Opus 5 answers for UltraEdit's outputs are in the Hugging Face dataset
Oshikaka/ultraedit-api-judge (gated with manual approval; `results/<judge>/videos.jsonl`); `api_judge.py import` turns
them into the result files that `summarize.py` reads.

**Pinned versions** (`pins.py`): the Hugging Face revisions of every model the scripts load, the SHA-256 of the
FiVE-Bench, NRVBench and VEFX-Bench files they import, and CoTracker3 (torch.hub commit 82e02e8 and the checkpoint's
SHA-256). A different file stops the evaluation; `--allow-other-code` runs it anyway.

## Protocol details

- **Source clips.** FiVE-Bench: the first 41 frames (16 fps) of each video, stretched to 832 × 480, cut to 4k + 1
  frames (7 videos have 25 to 37 frames). NRVBench: the first 41 native frames (30 fps), stretched to 832 × 480.
  IVEBench: a 41-frame window on a 16 fps axis and an 832:480 crop per video (`data/ivebench_motion.yaml`). All
  prompts are the benchmarks' own except IVEBench's, which were rewritten so that the source and target prompts differ
  in one slot and describe only what the window shows; IVEBench's instruction is kept for the instruction-based judges,
  so the IVEBench numbers are not comparable with IVEBench's official ones.
- **Subject phrases.** FiVE-Bench: its source and target objects. NRVBench: the subject of the first sentence of each
  prompt (`data/nrvbench_subjects.json`, a fixed dependency-parse rule). IVEBench: the manifest's phrases.
- **FiVE-Acc** is the mean of Qwen2.5-VL-7B's yes/no and multiple-choice accuracy; **NRVE-Acc** averages the per-edit
  score 20 · (phys · temp · instr)<sup>1/3</sup>; both are averaged over the categories with equal weight, as the
  official code does, and NRVE-Acc and S<sub>instr</sub> are then averaged over the three judges.
- **BG** excludes the union of the source and output subject masks (the source mask alone for a removal, the output
  mask alone for an addition), dilated by 16 px, and pools the squared error over the clip. The table reports it
  gated by GPT-5.5's edit success: a failed edit scores 0.
