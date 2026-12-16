<div align="center">

# UltraEdit: Text-Guided Editing with Adaptive Coupling

<p>
  <a href="https://oshikaka.github.io/"><b>Xinru Jiang</b></a><sup>1</sup> &nbsp;·&nbsp;
  <b>Armand Comas</b><sup>2</sup> &nbsp;·&nbsp;
  <b>Lei Lu</b><sup>3</sup> &nbsp;·&nbsp;
  <b>Yizhou Zhao</b><sup>4</sup> &nbsp;·&nbsp;
  <b>Xi Xiao</b><sup>5</sup>
  <br>
  <b>Chenrui Ma</b><sup>6</sup> &nbsp;·&nbsp;
  <b>Xiaomeng Yang</b><sup>1</sup> &nbsp;·&nbsp;
  <b>Xiao Wang</b><sup>7</sup> &nbsp;·&nbsp;
  <b>Octavia Camps</b><sup>1</sup> &nbsp;·&nbsp;
  <a href="https://lin-zhao-resolve.github.io/"><b>Lin Zhao</b></a><sup>1,†</sup>
</p>

<p>
  <sup>1</sup>Northeastern University &nbsp;
  <sup>2</sup>Google &nbsp;
  <sup>3</sup>Amazon &nbsp;
  <sup>4</sup>Carnegie Mellon University
  <br>
  <sup>5</sup>University of Alabama at Birmingham &nbsp;
  <sup>6</sup>University of Virginia &nbsp;
  <sup>7</sup>Oak Ridge National Laboratory
  <br>
  <sup>†</sup>Corresponding author
</p>

<p>
  <a href="https://arxiv.org/abs/2611.35262"><img src="https://img.shields.io/badge/arXiv-2611.35262-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://oshikaka.github.io/UltraEdit/"><img src="https://img.shields.io/badge/Project-Page-4f4ac2?logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://oshikaka.github.io/UltraEdit/#video"><img src="https://img.shields.io/badge/Video-3%20min-ff6fae?logo=youtube&logoColor=white" alt="Video"></a>
  <a href="https://huggingface.co/datasets/Oshikaka/SPRITE"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-SPRITE-ffc83d" alt="SPRITE benchmark"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="MIT license"></a>
  <br>
  <img src="https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/PyTorch-2.8-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch 2.8">
  <img src="https://img.shields.io/badge/GPU-AMD%20ROCm%20%7C%20NVIDIA%20CUDA-555" alt="AMD ROCm and NVIDIA CUDA">
</p>

<img src="assets/teaser.jpg" alt="UltraEdit edits images, videos, sound, speech and 3D assets" width="100%">

<p><b>The same update supports diverse edits across multiple modalities.</b> Without training, UltraEdit changes shape,
pose, motion, object count, color and material; adds, removes, swaps and moves objects; rewrites scene text; and
extends to sound, speech and 3D assets.</p>

</div>

---

**TL;DR.** UltraEdit is a training-free, inversion-free editor for flow models. Inside an attention-selected region, the
source and target copies start from pure noise and follow an SDE reference path with a matching posterior update; outside
it, editing starts later with fresh reference noise and Euler updates. One single-trajectory update edits images, video,
sound, speech and 3D.

## 🔥 News

- **[2026-12]** Code, notebooks with the paper's examples, and evaluation on SPRITE, PIE-Bench, FiVE-Bench, NRVBench and
  IVEBench are released.
- **[2026-11]** The paper is on [arXiv](https://arxiv.org/abs/2611.35262).

## ✨ Highlights

- **Structural edits without inversion or training.** Pose, shape, motion and object count change while identity and
  surroundings stay: **78.0%** edit success on SPRITE, our benchmark of 491 mostly structural edits (FlowEdit: 50.1%).
- **One trajectory, 38 transformer calls** per image edit on FLUX.1-dev; a zero edit returns the source exactly.
- **Video**: **53.05%** accuracy on FiVE-Bench with Wan2.1.
- **Beyond images**: the same update rule edits sound (TangoFlux), speech (F5-TTS) and 3D assets (TRELLIS), and runs on
  Stable Diffusion 3.

## 🎬 Video

<p align="center">
  <a href="https://oshikaka.github.io/UltraEdit/#video">
    <img src="docs/media/promo/readme-poster.jpg" alt="UltraEdit video (3 min, with sound)" width="80%">
  </a>
  <br>
  <a href="https://oshikaka.github.io/UltraEdit/#video"><b>▶ Watch the 3-minute video</b></a> ·
  <a href="https://github.com/Oshikaka/UltraEdit/raw/main/docs/media/promo/ultraedit_promo.mp4">Download MP4</a>
</p>

## 🧭 Method

<p align="center">
  <img src="docs/media/fig/coupling.png" alt="Adaptive coupling" width="100%">
</p>

<p align="center"><i>(a) Inversion follows an ODE trajectory, exact only if the inversion is exact. (b) FlowEdit draws fresh
noise at every step, a fixed point only if p<sub>tar</sub> translates p<sub>src</sub>. (c) UltraEdit couples the two
copies adaptively: inside the attention region the paired inputs start from pure noise, the source follows a forward SDE
path and the displacement takes the posterior step; outside, editing starts later with fresh reference noise and the
Euler step.</i></p>

- **Spatially adaptive coupling.** The edit region is read from the generator's own attention to the edited words.
  Inside it, the copies start at t = 1, so content can change shape, pose and position; outside it, the edit starts at
  t₀ = 0.92 and the rest of the source stays.
- **Source anchoring.** On images, the target copy attends to the source copy's keys and values. On every backbone, the
  edit is scaled back where the two copies already agree, and the last step keeps the source's detail outside the moving
  subject.

## 📦 What is in this repository

| Modality | Backbone | Python package | Command line | Notebook |
|---|---|---|---|---|
| 🖼️ Image | FLUX.1-dev | `ultraedit` (`ultraedit.image`) | `scripts/edit_image.py` | [01_image_editing](notebooks/01_image_editing.ipynb) |
| 🧲 Moving, flipping, scaling a subject | FLUX.1-dev | `ultraedit.apps.move` | `scripts/move_subject.py` | [02_moving_subjects](notebooks/02_moving_subjects.ipynb) |
| 🧩 SD3, other domains, several subjects, sequential edits, a one-word sign edit, seed diversity, zero edits | FLUX.1-dev, SD3 Medium | `ultraedit`, `ultraedit.sd3`, `ultraedit.apps.sequential` | `scripts/edit_image.py`, `scripts/edit_sd3.py` | [03_more_image_applications](notebooks/03_more_image_applications.ipynb) |
| 🎬 Video | Wan2.1-T2V-1.3B | `ultraedit.video` | `scripts/edit_video.py` | [04_video](notebooks/04_video.ipynb) |
| 🔊 Sound and speech | TangoFlux, F5-TTS v1 | `ultraedit.audio`, `ultraedit.speech` | `scripts/edit_audio.py`, `scripts/edit_speech.py` | [05_audio_and_speech](notebooks/05_audio_and_speech.ipynb) |
| 🧊 3D assets | TRELLIS-text-xlarge | `ultraedit.threed` | `scripts/edit_3d.py` | [06_3d](notebooks/06_3d.ipynb) |
| 📊 Benchmarks | — | `evaluation/` | `evaluation/*.py` | [evaluation/README.md](evaluation/README.md) |

The notebooks run the examples of the paper's figures (the teaser above and the other qualitative figures) with the
paper's prompts and seeds.

## 🛠️ Installation

One conda environment per modality group, on **AMD GPUs (ROCm)** or **NVIDIA GPUs (CUDA)**:

```bash
git clone https://github.com/Oshikaka/UltraEdit.git && cd UltraEdit
bash env/install.sh image                 # or video, audio (sound + speech), 3d, eval, eval-video
conda activate ultraedit                  # ultraedit-video, ultraedit-audio, ultraedit-3d, ... for the other groups
python env/check_install.py               # imports, GPU, versions
```

The platform is detected; `--platform rocm|cuda`, `--rocm 6.4|7.1` and `--cuda 12.8|12.6` choose the PyTorch wheels
explicitly. The groups pin different `diffusers` versions, which is why they are separate environments; `3d` also clones
TRELLIS at the pinned commit. Details and options: [env/README.md](env/README.md).

Model weights are downloaded from the Hugging Face Hub on first use (`python env/download_models.py <group>` fetches
them ahead of time). FLUX.1-dev and Stable Diffusion 3 Medium are gated: accept their licenses on the Hub and log in
(`huggingface-cli login` or `HF_TOKEN`). The video example clips come from the gated dataset
[Oshikaka/SPRITE](https://huggingface.co/datasets/Oshikaka/SPRITE) (automatic approval): accept its terms once, with the
same login. The image editor needs about 40 GB of GPU memory; the video editor was run on GPUs with 64 GB.

## 🚀 Quick start

**Image** (FLUX.1-dev):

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

`subject` is the phrase of the source prompt that names the edited subject; it guides the attention region. Without it,
the region comes from the words that the target prompt removes or adds.

**Video** (Wan2.1) and **sound** (TangoFlux) follow the same pattern, `load_editor` and then an edit call:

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

Speech (`ultraedit.speech`), 3D (`ultraedit.threed`) and SD3 (`ultraedit.sd3`) are shown in their notebooks and in the
docstrings of their packages and scripts. Every script shares the same options: `--cases FILE` (each script defaults to
its examples), `--only NAME ...`, `--seeds K ...`, `--out DIR`, `--skip-existing`, `--device`; results go to
`<out>/<name>/seed<k>.<ext>` with a `.json` of the settings.

<details>
<summary><b>Extension hooks of the image editor</b></summary>

<br>

`ue.edit(..., hooks=MyHooks())` takes a subclass of `ue.EditHooks`:

* `region(info)` replaces the edit region (for example with your own mask) and can set per-token start times;
* `source_path(info)` replaces the source that the forward path starts from; `ultraedit.apps.move` uses it to move,
  flip or scale a subject;
* `on_step(i, t, t_next, state)` observes the state after every step.

</details>

<details>
<summary><b>Environment variables</b></summary>

<br>

| Variable | Used by | Meaning |
|---|---|---|
| `ULTRAEDIT_OUT` | notebooks | output folder (default `outputs/`); each notebook writes to `$ULTRAEDIT_OUT/<notebook name>/` |
| `ULTRAEDIT_VIDEO_CLIPS` | video | folder with the example clips, for machines without internet access |
| `TRELLIS_ROOT` | 3D | TRELLIS checkout (set by `env/install.sh 3d`) |
| `HF_TOKEN` | all | Hugging Face token for the gated models and the video clips (or `huggingface-cli login`) |

</details>

## 📊 Evaluation

`evaluation/` runs UltraEdit on the benchmarks of the paper and computes the columns of its comparison tables.

* **Images** ([evaluation/README.md](evaluation/README.md)): SPRITE (491 edits, from the Hugging Face dataset
  [Oshikaka/SPRITE](https://huggingface.co/datasets/Oshikaka/SPRITE)) and PIE-Bench (700 edits, from its original
  release folder). Edit success judged by Qwen2.5-VL-7B / -32B, composite success, identity and background PSNR on
  successful edits; optional GPT-5.5 / Opus 5 judges with your own API keys.
* **Video** ([evaluation/video/README.md](evaluation/video/README.md)): FiVE-Bench (419 edits), NRVBench (180) and the
  IVEBench motion subset (59 edits, three seeds). The benchmarks' official accuracies, action success, instruction
  following, background PSNR with tracked subject masks, and the optional API judges.

```bash
python evaluation/run_ultraedit.py --benchmark sprite --out runs/sprite          # image environment
python evaluation/qwen_judge.py --benchmark sprite --run runs/sprite --model 7b  # eval environment; also --model 32b
python evaluation/background.py --benchmark sprite --run runs/sprite
python evaluation/summarize.py --benchmark sprite --run runs/sprite
```

Editing runs in the image or video environment; the judges and metrics run in the `eval` and `eval-video` environments.
The 32B judges need two 64 GB GPUs and the 72B judge four.

<details>
<summary><b>Repository layout</b></summary>

<br>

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
assets/         figures of this README
docs/           project page
```

</details>

## 📝 Citation

If you find UltraEdit useful in your research, please cite:

```bibtex
@article{ultraedit2026,
  title   = {UltraEdit: Text-Guided Editing with Adaptive Coupling},
  author  = {Jiang, Xinru and Comas, Armand and Lu, Lei and Zhao, Yizhou and Xiao, Xi and Ma, Chenrui and Yang, Xiaomeng and Wang, Xiao and Camps, Octavia and Zhao, Lin},
  journal = {arXiv preprint arXiv:2611.35262},
  year    = {2026}
}
```

## 🙏 Acknowledgements

The code builds on [FlowEdit](https://github.com/fallenshock/FlowEdit), FreeFlux (Wei et al., ICCV 2025), SynPS's
adaptive rotary weight, and [diffusers](https://github.com/huggingface/diffusers), and uses
[FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev),
[Stable Diffusion 3 Medium](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers),
[Wan2.1](https://github.com/Wan-Video/Wan2.1), [TangoFlux](https://github.com/declare-lab/TangoFlux),
[F5-TTS](https://github.com/SWivid/F5-TTS) and [TRELLIS](https://github.com/microsoft/TRELLIS). We thank their authors
for releasing their code and models.

## 📄 License

The code is released under the [MIT License](LICENSE). For questions, please open an
[issue](https://github.com/Oshikaka/UltraEdit/issues).
