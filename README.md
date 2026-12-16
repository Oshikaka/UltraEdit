# UltraEdit: Text-Guided Editing with Adaptive Coupling

<p align="center">
  <a href="https://oshikaka.github.io/UltraEdit/#video">
    <img src="docs/media/promo/readme-poster.jpg" alt="UltraEdit video (3 min, with sound)" width="100%">
  </a>
  <br>
  <a href="https://oshikaka.github.io/UltraEdit/#video"><b>▶ Watch the video</b></a> ·
  <a href="https://github.com/Oshikaka/UltraEdit/raw/main/docs/media/promo/ultraedit_promo.mp4">Download MP4</a> ·
  <a href="https://oshikaka.github.io/UltraEdit/">Project page</a> ·
  <a href="https://arxiv.org/abs/2611.35262">arXiv</a> ·
  <a href="https://huggingface.co/datasets/Oshikaka/SPRITE">SPRITE benchmark</a>
</p>

UltraEdit is a training-free, inversion-free editor for flow models. It edits a source from two prompts in a single
sampling trajectory and combines two parts:

* **Spatially adaptive coupling.** Inside an edit region selected from the model's own attention to the edited words,
  the source and target copies start from pure noise; the source copy follows a forward (SDE) path of the source and
  the target copy takes the matching posterior step, so content can change shape, pose and position. Outside the
  region, the edit starts later and uses fresh noise with the ODE (Euler) step, so the rest of the source stays.
* **Source anchoring.** On images, the target copy attends to the source copy's keys and values. On every backbone, the
  edit is scaled back where the two copies already agree, and the last step keeps the source's detail outside the
  moving subject. On images and 3D assets, a zero edit (target prompt = source prompt) returns the source exactly (for
  images, the VAE reconstruction of the source).

The same update edits images (FLUX.1-dev, Stable Diffusion 3), video (Wan2.1), sound (TangoFlux), speech (F5-TTS) and
3D assets (TRELLIS) without training.

## What is in this repository

| Modality | Backbone | Python package | Command line | Notebook |
|---|---|---|---|---|
| Image | FLUX.1-dev | `ultraedit` (`ultraedit.image`) | `scripts/edit_image.py` | [01_image_editing](notebooks/01_image_editing.ipynb) |
| Moving, flipping, scaling a subject | FLUX.1-dev | `ultraedit.apps.move` | `scripts/move_subject.py` | [02_moving_subjects](notebooks/02_moving_subjects.ipynb) |
| Other image tasks: SD3, other domains, several subjects, sequential edits, a one-word sign edit, seed diversity, zero edits | FLUX.1-dev, SD3 Medium | `ultraedit`, `ultraedit.sd3`, `ultraedit.apps.sequential` | `scripts/edit_image.py`, `scripts/edit_sd3.py` | [03_more_image_applications](notebooks/03_more_image_applications.ipynb) |
| Video | Wan2.1-T2V-1.3B | `ultraedit.video` | `scripts/edit_video.py` | [04_video](notebooks/04_video.ipynb) |
| Sound and speech | TangoFlux, F5-TTS v1 | `ultraedit.audio`, `ultraedit.speech` | `scripts/edit_audio.py`, `scripts/edit_speech.py` | [05_audio_and_speech](notebooks/05_audio_and_speech.ipynb) |
| 3D assets | TRELLIS-text-xlarge | `ultraedit.threed` | `scripts/edit_3d.py` | [06_3d](notebooks/06_3d.ipynb) |

The notebooks run the examples shown in the paper (the teaser and the other qualitative figures) with the paper's
prompts and seeds.

## Installation

One conda environment per modality group, on **AMD GPUs (ROCm)** or **NVIDIA GPUs (CUDA)**:

```bash
git clone https://github.com/Oshikaka/UltraEdit.git && cd UltraEdit
bash env/install.sh image                 # or video, audio (sound + speech), 3d; the platform is detected
conda activate ultraedit                  # ultraedit-video, ultraedit-audio, ultraedit-3d for the other groups
python env/check_install.py               # imports, GPU, versions
```

`--platform rocm|cuda`, `--rocm 6.4|7.1` and `--cuda 12.8|12.6` choose the PyTorch wheels explicitly. The groups pin
different `diffusers` versions, which is why they are separate environments. Details, tested platforms and options are
in [env/README.md](env/README.md).

`bash env/install.sh 3d` also clones TRELLIS at the pinned commit and sets `TRELLIS_ROOT` in the environment. Open the
notebooks with the Jupyter kernel `Python (<env name>)` that `install.sh` registers, or start `jupyter lab` inside the
activated environment.

Model weights are downloaded from the Hugging Face Hub on first use (`python env/download_models.py <group>` fetches
them ahead of time). FLUX.1-dev and Stable Diffusion 3 Medium are gated: accept their licenses on the Hub and log in
(`huggingface-cli login` or `HF_TOKEN`). The video example clips come from the gated dataset
[Oshikaka/SPRITE](https://huggingface.co/datasets/Oshikaka/SPRITE) (automatic approval): accept its terms once, with the
same login.

The image editor needs about 40 GB of GPU memory; the video editor was run on GPUs with 64 GB.

## Quick start

Image (FLUX.1-dev):

```python
import ultraedit as ue        # import before torch (sets CUBLAS_WORKSPACE_CONFIG for deterministic kernels)

ed = ue.load_editor()
case = dict(image="examples/image/inputs/peacock.png",
            source_prompt="A peacock dragging its long tail on green grass.",
            target_prompt="A peacock fanning its tail on green grass.",
            subject="a peacock")
res = ue.edit(ed, case, seed=0)
res.image.save("peacock_fan.png")
```

```bash
python scripts/edit_image.py --image examples/image/inputs/peacock.png --subject "a peacock" \
    --source-prompt "A peacock dragging its long tail on green grass." \
    --target-prompt "A peacock fanning its tail on green grass." --out outputs/image
# -> outputs/image/peacock/seed0.png (+ seed0.json)
```

Every script follows the same conventions: `--cases FILE` (a YAML case file; each script defaults to its examples),
`--only NAME ...`, `--seeds K ...`, `--out DIR`, `--skip-existing`, `--device`; results go to
`<out>/<name>/seed<k>.<ext>` with a `.json` of the settings. `python scripts/<script>.py --help` lists the options.

`subject` is the phrase of the source prompt that names the edited subject; it guides the attention region. Without it,
the region comes from the words that the target prompt removes or adds.

Other modalities follow the same pattern (`load_editor`, then an edit call):

```python
from ultraedit.video import load_editor, fetch_clips, read_cases, edit_case, write_mp4
fetch_clips()                                            # example clips, downloaded once
ed = load_editor()                                       # Wan2.1-T2V-1.3B
res = edit_case(ed, read_cases()["cat_lie_down"])
write_mp4("cat_lie_down.mp4", res.frames)
```

```python
from ultraedit.audio import load_editor, prepare_source, edit_sound, save_audio
ed = load_editor()                                       # TangoFlux
src = prepare_source(ed, "examples/audio/dog.flac")
res = edit_sound(ed, src, "A dog barks in a quiet backyard", "A cat meows in a quiet backyard", subject="dog", seed=1)
save_audio("dog_to_cat.wav", res.wav)
```

Speech (`ultraedit.speech`), 3D (`ultraedit.threed`; installing TRELLIS by hand is described in
[env/requirements/threed.md](env/requirements/threed.md)) and SD3 (`ultraedit.sd3`) are shown in their notebooks and
in the docstrings of their packages and scripts.

### Extension hooks (image editor)

`ue.edit(..., hooks=MyHooks())` takes a subclass of `ue.EditHooks`:

* `region(info)` replaces the edit region (for example with your own mask) and can set per-token start times;
* `source_path(info)` replaces the source that the forward path starts from; `ultraedit.apps.move` uses it to move,
  flip or scale a subject;
* `on_step(i, t, t_next, state)` observes the state after every step.

### Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `ULTRAEDIT_OUT` | notebooks | output folder (default `outputs/`); each notebook writes to `$ULTRAEDIT_OUT/<notebook name>/` |
| `ULTRAEDIT_VIDEO_CLIPS` | video | folder with the example clips, for machines without internet access |
| `TRELLIS_ROOT` | 3D | TRELLIS checkout (set by `env/install.sh 3d`) |
| `HF_TOKEN` | all | Hugging Face token for the gated models and the video clips (or `huggingface-cli login`) |

## Evaluation

`evaluation/` runs UltraEdit on the benchmarks of the paper and computes the columns of its comparison tables.

* **Images** ([evaluation/README.md](evaluation/README.md)): SPRITE (491 edits, loaded from the Hugging Face dataset
  [Oshikaka/SPRITE](https://huggingface.co/datasets/Oshikaka/SPRITE)) and PIE-Bench (700 edits, from its original
  release folder). Edit success judged by Qwen2.5-VL-7B / -32B, composite success, identity and background PSNR on
  successful edits; optional GPT-5.5 / Opus 5 judges with your own API keys.
* **Video** ([evaluation/video/README.md](evaluation/video/README.md)): FiVE-Bench (419 edits), NRVBench (180) and the
  IVEBench motion subset (59 edits, three seeds). The benchmarks' official accuracies, action success, instruction
  following, background PSNR with tracked subject masks, and the optional API judges.

```bash
python evaluation/run_ultraedit.py --benchmark sprite --out runs/sprite          # image environment
python evaluation/qwen_judge.py --benchmark sprite --run runs/sprite --model 7b  # evaluation environment; also --model 32b
python evaluation/background.py --benchmark sprite --run runs/sprite
python evaluation/summarize.py --benchmark sprite --run runs/sprite
```

Editing runs in the image or video environment; the judges and metrics run in the evaluation environments described
in [env/README.md](env/README.md). The 32B judges need two 64 GB GPUs and the 72B judge four.

## Repository layout

```
ultraedit/
  image/        FLUX.1-dev editor: coupling, attention region, coupled K,V attention, scaling back, last step
  apps/         applications on the image editor: move / flip / scale a subject, sequential edits
  sd3/          Stable Diffusion 3 Medium backbone
  video/        Wan2.1 editor (per-frame region, agreement gate)
  audio/        TangoFlux sound editor (region on the time axis)
  speech/       F5-TTS speech editor (word-aligned region, timing warp)
  threed/       TRELLIS editor (structure and latent stages) and a point renderer
scripts/        command-line entry points
examples/       inputs and case files of the paper's examples
notebooks/      the paper's qualitative results, one notebook per topic
evaluation/     benchmark evaluation: SPRITE and PIE-Bench; video/: FiVE-Bench, NRVBench, IVEBench motion
env/            environment setup for ROCm and CUDA
docs/           project page
```

## Citation

```bibtex
@article{ultraedit2026,
  title   = {UltraEdit: Text-Guided Editing with Adaptive Coupling},
  author  = {Jiang, Xinru and Comas, Armand and Lu, Lei and Zhao, Yizhou and Xiao, Xi and Ma, Chenrui and Yang, Xiaomeng and Wang, Xiao and Camps, Octavia and Zhao, Lin},
  journal = {arXiv preprint arXiv:2611.35262},
  year    = {2026}
}
```

## Acknowledgements

The code builds on [FlowEdit](https://github.com/fallenshock/FlowEdit), FreeFlux (Wei et al., ICCV 2025), SynPS's
adaptive rotary weight, and [diffusers](https://github.com/huggingface/diffusers), and uses
[FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev),
[Stable Diffusion 3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers),
[Wan2.1](https://github.com/Wan-Video/Wan2.1), [TangoFlux](https://github.com/declare-lab/TangoFlux),
[F5-TTS](https://github.com/SWivid/F5-TTS) and [TRELLIS](https://github.com/microsoft/TRELLIS).

## License

The code is released under the [MIT License](LICENSE).
