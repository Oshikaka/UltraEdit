# Evaluation

Code to evaluate the UltraEdit image editor on **SPRITE** and **PIE-Bench** with the protocol of the paper's image
editing comparison: edit success judged by Qwen2.5-VL, by GPT-5.5 and by Opus 5 (Anthropic), composite success,
identity and background preservation. Video benchmarks: see [`video/README.md`](video/README.md).

| file | what it does |
|---|---|
| `benchmarks.py` | loads SPRITE and PIE-Bench as lists of edits (prompts, subject phrase, instruction, check question, ...) |
| `run_ultraedit.py` | runs the editor on a benchmark: `<run>/<edit id>/seed<k>.png` |
| `qwen_judge.py` | Qwen2.5-VL-7B / -32B judge: yes/no probabilities per edit -> `<run>/qwen_7b.csv`, `qwen_32b.csv` |
| `background.py` | background PSNR per edit -> `<run>/background.csv` |
| `api_judge.py` | GPT-5.5 / Opus 5 judge (paid API calls) -> `<run>/api_<provider>__<model>.jsonl` |
| `summarize.py` | the benchmark numbers of a run from these files |
| `pie_source_pass.txt` | the 152 PIE-Bench edits whose source image already passes the check (left out of PIE-Bench BG@Edit) |

## Data

- **SPRITE** (491 edits on 207 images) is the Hugging Face dataset
  [Oshikaka/SPRITE](https://huggingface.co/datasets/Oshikaka/SPRITE). It is gated with automatic approval: accept the
  terms on the dataset page and log in (`huggingface-cli login`); the scripts download it on first use. `--data DIR`
  uses a local copy instead (the folder with `edits.jsonl` and `images/`).
- **PIE-Bench** (700 edits) is the original release of PIE-Bench from the
  [PnP-Inversion repository](https://github.com/cure-lab/PnPInversion): pass its folder, which holds
  `mapping_file.json` and `annotation_images/`, with `--data`. The prompts are used without the brackets; the subject
  phrase is the source word of the blended word; the check question is `Does this figure show "<target prompt>"?`.

## Environments

`run_ultraedit.py` runs in the image environment (`env/requirements/image.txt`). The judges, `background.py` and
`summarize.py` run in the evaluation environment (`env/requirements/eval.txt`, installed after torch and torchvision
as described in its header; Qwen2.5-VL needs transformers 4.57). The SPRITE dataset, Qwen2.5-VL and CLIPSeg are pinned
to the revisions the paper used.
The Qwen2.5-VL-32B judge needs about 70 GB of GPU memory: two 64 GB GPUs (the default `--device auto` spreads the
model over all visible GPUs) or one 80 GB GPU.

## Running

```bash
# 1. edit (SPRITE at seed 0, PIE-Bench at seed 42); one process per GPU with --shard i --num-shards n
python evaluation/run_ultraedit.py --benchmark sprite --out runs/sprite
python evaluation/run_ultraedit.py --benchmark pie --data PIE-Bench_v1 --out runs/pie

# 2. Qwen2.5-VL judges (SPRITE: 7B and 32B; PIE-Bench: 7B)
python evaluation/qwen_judge.py --benchmark sprite --run runs/sprite --model 7b
python evaluation/qwen_judge.py --benchmark sprite --run runs/sprite --model 32b
python evaluation/qwen_judge.py --benchmark pie --data PIE-Bench_v1 --run runs/pie --model 7b

# 3. background PSNR
python evaluation/background.py --benchmark sprite --run runs/sprite
python evaluation/background.py --benchmark pie --data PIE-Bench_v1 --run runs/pie

# 4. optional: API judges (paid; OPENAI_API_KEY / ANTHROPIC_API_KEY; OPUS_MODEL = your provider's model id of Opus 5)
python evaluation/api_judge.py --benchmark sprite --run runs/sprite --provider openai --model gpt-5.5
python evaluation/api_judge.py --benchmark sprite --run runs/sprite --provider anthropic --model "$OPUS_MODEL"

# 5. numbers
python evaluation/summarize.py --benchmark sprite --run runs/sprite
python evaluation/summarize.py --benchmark pie --data PIE-Bench_v1 --run runs/pie
```

- **Resuming.** Every step skips what is already done, so it can be stopped and resumed, and a run on a subset
  (`--only`) adds to the result files. `run_ultraedit.py --overwrite` makes existing outputs again (then remove the
  result files of that run). There is no `--skip-existing` flag: skipping is always on.
- **Shards.** With `--shard i --num-shards n`, every step writes its own shard file (`qwen_7b.shard0-of-8.csv`,
  `api_openai__gpt-5.5.shard0-of-8.jsonl`, ...); `summarize.py` and later runs read a result file together with its
  shard files.
- **Seeds.** `--seeds K ...` runs, judges and measures other seeds than the protocol seed; the result files hold one
  row per (edit, seed), and `summarize.py --seed K` reports one seed.
- **Incomplete results.** `summarize.py` computes a number only when every edit it needs has a result for that seed;
  otherwise it prints what is missing and exits with status 1. `--judges 7b` computes the SPRITE numbers from the 7B
  judge alone, on purpose.
- **API calls.** An answer that cannot be parsed is asked again at most twice (`--parse-retries`), a refusal at most
  once (`--refusal-retries`); every paid retry is printed.

Relative paths are relative to the current directory. On one MI250X GPU (64 GB), an edit takes about 15 s.

The judgments behind the paper's GPT and Opus columns (made on the paper's outputs) are stored in the Hugging Face
dataset [Oshikaka/ultraedit-api-judge](https://huggingface.co/datasets/Oshikaka/ultraedit-api-judge) (gated, approval
by hand). `summarize.py` reads its results files directly and keeps the UltraEdit rows:
`python evaluation/summarize.py --benchmark sprite --run runs/sprite --api <pack>/results/<judge>/images.jsonl`.

## Metrics

**SPRITE** (491 edits; Comp. and Id@Edit over the 461 edits that keep their subject, i.e. all but the delete and swap
edits, where the subject is removed or replaced by design).

- **Edit (Qwen)**: each of Qwen2.5-VL-7B and -32B gives the probability of *yes* (from the logits of the first answer
  token) for the check question on the output (`p_check`) and for "has the requested edit been clearly carried out?"
  on the source and the output (`p_edit`); the edit passes when the mean over the two judges of
  (`p_check` + `p_edit`) / 2 is at least 0.5.
- **Comp.**: the edit passes, the 7B judge finds the same individual (`p_identity` > 0.5) and the 32B judge finds no
  visible artifacts (`p_artifact` < 0.5).
- **Id@Edit**: mean of 1[pass] x `p_identity` (7B): a failed edit scores 0.
- **BG@Edit**: mean of 1[pass] x PSNR (dB) outside the union of the CLIPSeg masks of the subject phrase on the source
  and on the output, dilated by 16 pixels; a failed edit scores 0 dB.

**PIE-Bench** (700 edits).

- **VQA**: mean probability of *yes* of Qwen2.5-VL-7B for the check question on the output, in percent.
- **BG@Edit**: mean of 1[VQA >= 50] x PSNR of the unedited part (both images multiplied by 1 - edit mask, PSNR over
  the whole image, as in the PIE-Bench evaluation code), over the 404 edits that have an unedited part and whose source
  does not already pass the check (`pie_source_pass.txt`).

**GPT / Opus** (both benchmarks): one call per edit at the provider's default settings; the judge sees the source,
the output, the instruction and the check question and answers in JSON (`edit_success`, `preserved`, `artifacts`);
the column is the rate of `edit_success`.

All Qwen2.5-VL probabilities are stored with 4 decimals and the numbers are computed from the stored values. The judges
run in bfloat16, so their probabilities can differ slightly between GPU models, which can move an edit that lies at a
threshold to the other side. The judges use eager attention in the vision encoder (`--attn mixed`): with torch 2.8 on
ROCm, SDPA in the vision encoder gives wrong features.
