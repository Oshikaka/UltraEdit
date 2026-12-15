# 3D (TRELLIS-text-xlarge): installation notes

The 3D editor runs TRELLIS's own model code from an upstream clone at a pinned commit; nothing of TRELLIS is vendored.
By default (`backend="torch"`) it needs **none of TRELLIS's compiled extensions** (spconv, flash-attn, xformers,
kaolin, nvdiffrast, diff-gaussian-rasterization): `ultraedit/threed/shims/` provides pure-PyTorch stand-ins for the
parts of spconv (stride-1 submanifold convolution), xformers (block-diagonal attention through PyTorch SDPA) and kaolin
(a no-op shape check) that TRELLIS inference uses, dense attention runs through PyTorch SDPA, and the figures are
point renders of the Gaussians (no rasterizer). The same path runs on AMD and NVIDIA GPUs; it is the setting of the
paper's 3D results.

`bash env/install.sh 3d` does all of the steps below (env `ultraedit-3d`, TRELLIS clone, `TRELLIS_ROOT`); the
manual path follows.

## 1. Python packages

```bash
conda create -n ultraedit-3d python=3.11 -y && conda activate ultraedit-3d
# AMD (ROCm 6.4):
pip install torch==2.8.0+rocm6.4 torchvision==0.23.0+rocm6.4 --index-url https://download.pytorch.org/whl/rocm6.4
# NVIDIA (CUDA 12.8):
# pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r env/requirements/threed.txt
pip install -r env/requirements/notebook.txt          # notebook 06 and the tests
```

## 2. TRELLIS code (pinned commit, with the FlexiCubes submodule)

```bash
git clone --recursive https://github.com/microsoft/TRELLIS.git
git -C TRELLIS checkout 193e0502b5cb3eb5997ec457d5340e95d09b158e
git -C TRELLIS submodule update --init --recursive        # FlexiCubes 815e075a
export TRELLIS_ROOT=$PWD/TRELLIS
```

Do not run TRELLIS's `setup.sh` for the default backend and do not `pip install` TRELLIS: the editor imports only
`trellis.models` and `trellis.modules` from `TRELLIS_ROOT` and bypasses `trellis/__init__.py` (which would import the
pipelines, rembg, open3d and nvdiffrast).

## 3. Weights

Downloaded from Hugging Face on first use (6.3 GB): `microsoft/TRELLIS-text-xlarge` (4.1 GB: the two flow models,
`pipeline.json`), three decoders from `microsoft/TRELLIS-image-large` (0.5 GB: occupancy, Gaussians, mesh; only these
files are fetched) and `openai/clip-vit-large-patch14` (1.7 GB: text encoder); `python env/download_models.py 3d`
fetches them ahead of time. Offline nodes: download once on a node with internet, then
set `HF_HUB_OFFLINE=1`.

## 4. Run

```bash
python scripts/edit_3d.py --out outputs/threed      # the 21 edits of examples/threed/cases.yaml
python scripts/edit_3d.py --only car_blue horse_wings --out outputs/threed
python scripts/edit_3d.py --regenerate --out outputs/threed/regenerated
python scripts/edit_3d.py --source-prompt "a red sports car with its doors closed" \
    --target-prompt "a blue sports car with its doors closed" --region box --out outputs/threed/mine
```

Outputs: `<out>/<name>/seed<k>.{pt,ply,png,json}` (latents, 3D Gaussian splatting PLY, four point renders,
settings) and `<out>/sources/<source>/source.{pt,ply,png}`. The paper's source assets ship as latents
(`examples/threed/sources/*.npz`, 5 MB) and are edited by default: `--regenerate` generates them from their prompts
instead. `--seeds K ...` runs other seeds, `--skip-existing` skips finished edits. An edit takes about 35 s on one
AMD MI250X GCD (two stages of 25 steps, two copies; plus a few seconds to write the PLY). `load_editor()` sets
`torch.use_deterministic_algorithms(True, warn_only=True)`, so repeated runs with the same seed give the same asset;
`import ultraedit` sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`. The editor's functions run under `torch.no_grad()`; the
global gradient mode is not changed.

## NVIDIA: optional native backend

`load_editor(backend="native")` / `scripts/edit_3d.py --backend native` uses TRELLIS's own backends instead of the
stand-ins (`ATTN_BACKEND`, `SPARSE_BACKEND`, `SPARSE_ATTN_BACKEND` from the environment, TRELLIS's defaults
otherwise: flash-attn and spconv). Install them as TRELLIS's README describes (for example
`. ./setup.sh --basic --xformers --flash-attn --spconv` inside the clone; kaolin may be skipped, the stand-in is used
when it is missing). It is faster, but sparse convolution and attention kernels differ, so results differ slightly
from those of the default backend.

## Tested

| Platform | Env | Result |
|---|---|---|
| AMD MI250X, ROCm 6.4, torch 2.8.0+rocm6.4 | this file | tested (install and editing) |
| NVIDIA | — | not tested by us |
