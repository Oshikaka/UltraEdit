# Environments

UltraEdit runs on AMD GPUs (ROCm) and NVIDIA GPUs (CUDA). Each modality group gets its own conda environment, because
the groups pin different `diffusers` / `transformers` versions: the FLUX image editor uses diffusers 0.30.1 (it relies
on FluxPipeline internals such as `vae_scale_factor` and `_unpack_latents`, which later releases changed), while Wan2.1
video and TangoFlux sound need diffusers 0.34.0.

## Quick start

```bash
bash env/install.sh image                 # platform detected (nvidia-smi -> CUDA, /dev/kfd -> ROCm)
conda activate ultraedit
python env/download_models.py image sd3   # optional (weights also download on first use); sd3 only for notebook 03
jupyter lab notebooks/                    # or: python scripts/edit_image.py --help
```

Inside the activated env, `jupyter lab` runs the notebooks with the env's Python; from a Jupyter started elsewhere,
pick the kernel `Python (ultraedit)` that `install.sh` registers.

`install.sh` needs conda (Miniforge or Anaconda; it creates the env from conda-forge) and internet access. It installs
torch from the PyTorch wheel index of your platform, the pinned packages of `env/requirements/`, this repository in
editable mode, Jupyter (`notebook.txt`, the same versions for every group), registers a Jupyter kernel
`Python (<env name>)`, and finally runs `env/check_install.py`. On a machine without a visible GPU (for example a
login node), pass the platform explicitly: `--platform rocm` or `--platform cuda`, and `--rocm 7.1` for MI350X /
MI355X (the automatic choice of the ROCm 7.1 wheels needs the GPU to be visible).

| Group | Default env | Notebooks and scripts | Packages | torch wheels |
|---|---|---|---|---|
| `image` | `ultraedit` | 01, 02, 03; `edit_image.py`, `move_subject.py`, `edit_sd3.py` | `image.txt` | torch |
| `video` | `ultraedit-video` | 04; `edit_video.py` | `video.txt` | torch, torchvision |
| `audio` | `ultraedit-audio` | 05 (sound and speech); `edit_audio.py`, `edit_speech.py` | `speech.txt`, `audio.txt`, then `f5-tts==1.1.22 --no-deps` | torch, torchaudio |
| `3d` | `ultraedit-3d` | 06; `edit_3d.py` | `threed.txt`, plus a TRELLIS clone at the pinned commit | torch, torchvision |
| `eval` | `ultraedit-eval` | `evaluation/` judges, background PSNR, summaries (SPRITE, PIE-Bench) | `eval.txt` | torch, torchvision |
| `eval-video` | `ultraedit-eval-video` | `evaluation/video/` metrics (FiVE-Bench, NRVBench, IVEBench) | `eval_video.txt` | torch, torchvision |

The `.md` files next to the requirement files explain the special steps (`speech.md`: why f5-tts is installed without
its dependencies; `threed.md`: TRELLIS without its compiled extensions; `video.md`, `audio.md`: weights, determinism;
`eval_video.md`: the benchmarks' own evaluation code).

## Evaluation

The evaluation scripts score edits; they do not edit. `evaluation/run_ultraedit.py` and
`evaluation/video/run_ultraedit.py` make the edits in the `image` and `video` environments, and the judges and
metrics run in `eval` (images: [evaluation/README.md](../evaluation/README.md)) and `eval-video` (videos:
[evaluation/video/README.md](../evaluation/video/README.md)). These are two environments because `eval.txt` and
`eval_video.txt` pin different numpy and Pillow versions. Both use transformers 4.57.1, which is too new for the
editors. The evaluation groups skip Jupyter. GPU memory: the Qwen2.5-VL-7B judge, the tracker and FiVE-Bench's
metrics fit on one 64 GB GPU. Qwen2.5-VL-32B, Qwen3-VL-32B and VEFX-Reward-32B need two 64 GB GPUs, and
Qwen2.5-VL-72B needs four; the scripts spread a judge over all visible GPUs.

## Platforms

| GPU | Option | torch | Status |
|---|---|---|---|
| AMD MI250X, MI210 (gfx90a) | `--platform rocm --rocm 6.4` (default on AMD) | 2.8.0+rocm6.4 | **Tested**: install and editing (all four groups), evaluation scripts |
| AMD MI300X (gfx942) | `--rocm 6.4` or `--rocm 7.1` | 2.8.0+rocm6.4 / 2.10.0+rocm7.1 | Not tested |
| AMD MI350X / MI355X (gfx950) | `--rocm 7.1` (chosen automatically when a gfx950 GPU is found) | 2.10.0+rocm7.1 | Environments install and import; editing not tested |
| NVIDIA | `--platform cuda --cuda 12.8` (default) or `--cuda 12.6` | 2.8.0 (cu128 / cu126) | Environments install and import; editing not tested on NVIDIA GPUs |

All other package versions are the same on every platform. The torch ROCm wheels bundle the ROCm libraries; only the
amdgpu driver has to be installed. With an older NVIDIA driver, try `--cuda 12.6`.

## install.sh options

```
bash env/install.sh <image|video|audio|3d|eval|eval-video> [options]
  --platform rocm|cuda     default: detected
  --rocm 6.4|7.1           AMD wheels (default 6.4; 7.1 on gfx950)
  --cuda 12.8|12.6         NVIDIA wheels (default 12.8)
  --name NAME              env name (default: ultraedit, ultraedit-video, ultraedit-audio, ultraedit-3d,
                           ultraedit-eval, ultraedit-eval-video)
  --prefix DIR             create the env at a path instead (e.g. on a large project filesystem)
  --current                install into the active environment (conda or venv) instead of creating one
  --python VERSION         default 3.11 (the tested version)
  --no-notebook            skip Jupyter (notebook.txt)
  --no-kernel              do not register a Jupyter kernel
  --trellis-dir DIR        3d: where TRELLIS is cloned (default <env>/src/TRELLIS)
```

The script refuses to overwrite an existing env. In a new conda env it sets `PYTHONNOUSERSITE=1` (packages in
`~/.local` cannot leak in) and, for `3d`, `TRELLIS_ROOT`; both are also written into the Jupyter kernel.

### Without the script

Any Python 3.11 environment works; install torch first, from the platform's index, so that pip does not replace it:

```bash
python3.11 -m venv ~/venvs/ultraedit && source ~/venvs/ultraedit/bin/activate    # outside the repository
# AMD:    pip install torch==2.8.0+rocm6.4 --index-url https://download.pytorch.org/whl/rocm6.4
# NVIDIA: pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r env/requirements/image.txt
pip install --no-deps -e .
pip install -r env/requirements/notebook.txt        # Jupyter, for the notebooks
```

For video add `torchvision==0.23.0` to the torch line and use `video.txt`; for sound and speech add
`torchaudio==2.8.0`, use `speech.txt` and `audio.txt`, then `pip install --no-deps f5-tts==1.1.22`; for 3D add
`torchvision==0.23.0`, use `threed.txt` and follow `threed.md` for TRELLIS (`install.sh 3d` clones it and sets
`TRELLIS_ROOT` for you). The same pins are available as extras of
the package: `pip install -e ".[image]"`, `".[video]"`, `".[audio,speech]"`, `".[threed]"`, `".[eval]"`,
`".[eval-video]"`, plus `".[notebook]"` (one of these extras per environment). The evaluation groups need torchvision
next to torch. After `eval_video.txt`, `eval-video` also needs `pip install --no-deps pyiqa==0.1.16` (NIQE). pyiqa
declares transformers >= 5, while the judges need the pinned 4.57.1; `install.sh eval-video` handles this, and
`eval_video.md` has the details.

## Model weights

Weights come from the Hugging Face Hub and are cached in `HF_HOME` (default `~/.cache/huggingface`).

| Group | Repository | Size | Notes |
|---|---|---|---|
| image | `black-forest-labs/FLUX.1-dev` | 33.7 GB | gated: accept the license on the model page |
| image | `CIDAS/clipseg-rd64-refined` | 0.6 GB | moving subjects |
| sd3 | `stabilityai/stable-diffusion-3-medium-diffusers` | 15.5 GB | gated; only for the SD3 example (notebook 03) |
| video | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | 28.9 GB | |
| video | dataset `Oshikaka/SPRITE`, folder `ultraedit_examples/video/` | 0.12 GB | the example clips; gated with automatic approval |
| audio | `declare-lab/TangoFlux` | 4.1 GB | sound |
| audio | `google/flan-t5-large` | 3 MB | tokenizer and config only; the T5 weights are inside TangoFlux |
| audio | `SWivid/F5-TTS` (`F5TTS_v1_Base`) | 1.35 GB | speech |
| audio | `charactr/vocos-mel-24khz` | 54 MB | speech vocoder |
| audio | `facebook/wav2vec2-base-960h` | 0.38 GB | speech forced alignment |
| 3d | `microsoft/TRELLIS-text-xlarge` | 4.1 GB | the two flow models |
| 3d | `microsoft/TRELLIS-image-large` | 0.5 GB | three decoders only |
| 3d | `openai/clip-vit-large-patch14` | 1.7 GB | text encoder |
| eval | `Qwen/Qwen2.5-VL-7B-Instruct` | 16.6 GB | judge |
| eval | `Qwen/Qwen2.5-VL-32B-Instruct` | 68.3 GB | judge |
| eval | `CIDAS/clipseg-rd64-refined`; dataset `Oshikaka/SPRITE` | 0.6 GB; 0.08 GB | background mask; the SPRITE benchmark (gated with automatic approval) |
| eval-video | the two Qwen2.5-VL judges above | | FiVE-Acc, NRVBench judges |
| eval-video | `Qwen/Qwen3-VL-32B-Instruct` | 66.7 GB | action success (IVEBench) |
| eval-video | `viskoplatform/VEFX-Reward-32B` | 66.7 GB | instruction following (IVEBench) |
| eval-video | `IDEA-Research/grounding-dino-base`, `facebook/sam2.1-hiera-large` | 0.9 GB + 0.9 GB | subject tracking for the background PSNR |
| eval-video | `openai/clip-vit-large-patch14` | 1.7 GB | CLIP scores |
| eval-video-72b | `Qwen/Qwen2.5-VL-72B-Instruct` | 146.8 GB | NRVBench's largest judge |

For the gated repositories, accept the terms on the Hub page once, then log in with `huggingface-cli login` (or set
`HF_TOKEN`). `python env/download_models.py [image] [sd3] [video] [audio] [3d]` downloads exactly the files the
editors load (`--list` prints the table; `--list --online-sizes` asks the Hub for exact sizes). The group `image`
does not include SD3: notebook 03 and `scripts/edit_sd3.py` also need `sd3`. The evaluation weights are not part of
`all`: `python env/download_models.py eval` (about 86 GB) or `eval-video [eval-video-72b]` (about 222 GB, plus
147 GB for the 72B judge). The video benchmarks themselves, their evaluation code and the torch.hub models (DINO,
CoTracker3) are fetched as described in `evaluation/video/README.md`.

## Checking an installation

```bash
python env/check_install.py                  # groups found in the active env
python env/check_install.py --group audio --models
```

It prints Python, torch, the ROCm / CUDA version and the visible GPUs (with a check that the torch build has kernels
for their architecture), runs a small matmul on the GPU, imports every module of each group, compares the installed
versions with `env/requirements/`, and with `--models` checks the Hugging Face cache. No weights are loaded.

## Determinism

- `import ultraedit` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` (import it before torch, as the scripts and notebooks do),
  and every `load_editor()` turns on `torch.use_deterministic_algorithms(True, warn_only=True)`, so repeated runs with
  the same seed on one machine give the same output.
- Other GPUs and other library versions use different floating-point kernels and give slightly different samples.

## Notes for AMD GPUs

- torch 2.8 on ROCm 6.4 computes `scaled_dot_product_attention` wrongly when k and v have different strides (we did
  not see it with torch 2.10 on ROCm 7.1). The editors make q, k, v contiguous before attention (harmless elsewhere);
  `check_install.py` reports whether your stack has the bug.
- MIOpen keeps a per-user database of tuned kernels. When several processes start at once, or the home directory is
  on a shared filesystem, give each process its own directory:
  `export MIOPEN_USER_DB_PATH=/tmp/miopen-$USER-$GPU MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH`.
- The Wan2.1 and TangoFlux VAEs run with MIOpen disabled (`torch.backends.cudnn.flags(enabled=False)`): under
  deterministic mode MIOpen's 3D-convolution search takes minutes per call. The code does this; nothing to set.
- One process per GPU: select it with `HIP_VISIBLE_DEVICES` (an MI250X card shows up as two GPUs).

## HPC tips

- Compute nodes without internet: run `install.sh` and `env/download_models.py` on a login node with the same
  `HF_HOME` (on a shared filesystem), then set `HF_HUB_OFFLINE=1` in the jobs. For video, the clips are fetched into
  `examples/video/clips/` by the notebook; offline, copy them to a folder and set `ULTRAEDIT_VIDEO_CLIPS` to it.
- Login nodes often have no GPU, so `install.sh` cannot detect the platform there: pass `--platform rocm` (plus
  `--rocm 7.1` for MI350X / MI355X) or `--platform cuda`. `check_install.py` on the GPU node then confirms that the
  torch build has kernels for the GPU.
- Put environments, `HF_HOME` and the pip cache (`PIP_CACHE_DIR`) on a large filesystem rather than a small home
  quota (`--prefix` places the env anywhere). Some clusters mount home read-only on compute nodes: write outputs to a
  scratch directory (`--out` for the scripts, `ULTRAEDIT_OUT` for the notebooks).
- Add `ulimit -c 0` to job scripts: a crashing GPU process can write a core dump of tens of GB.
- If the cluster provides a system ROCm module, loading the version that matches the wheels (6.4 for `--rocm 6.4`)
  avoids mixing two ROCm versions in one process.

## Troubleshooting

- `HIP error: invalid device function` or "no kernel image is available": the torch build has no kernels for your GPU
  (for example gfx950 with the 6.4 wheels). Reinstall with `--rocm 7.1`; `check_install.py` names the missing
  architecture.
- `pip` warns that f5-tts requirements (gradio, ...) are missing: expected, see `requirements/speech.md`. `pydub`
  warns that ffmpeg is not found: harmless.
- `401` / `403` / `GatedRepoError` from the Hub: accept the terms of FLUX.1-dev, SD3 Medium or the SPRITE dataset and
  log in.
- A package from `~/.local` shadows the environment's: `export PYTHONNOUSERSITE=1` (set automatically in envs made by
  `install.sh`).
