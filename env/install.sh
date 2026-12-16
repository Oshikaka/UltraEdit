#!/usr/bin/env bash
# Create a conda environment for one UltraEdit modality group and install everything it needs:
# torch from the platform's wheel index, the pinned packages of env/requirements/, this repository (editable),
# Jupyter, and a Jupyter kernel. See env/README.md.
#
#   bash env/install.sh image                      # FLUX image editing (+ SD3, applications) -> env "ultraedit"
#   bash env/install.sh video --platform cuda      # Wan2.1 video on NVIDIA                   -> env "ultraedit-video"
#   bash env/install.sh audio --rocm 7.1           # sound + speech on MI300 / MI355X          -> env "ultraedit-audio"
#   bash env/install.sh 3d --name my3d             # TRELLIS 3D (also clones TRELLIS)          -> env "my3d"
#   bash env/install.sh eval                       # judges / metrics of evaluation/           -> env "ultraedit-eval"
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REQ="$REPO/env/requirements"

usage() {
    cat <<'EOF'
Usage: bash env/install.sh <group> [options]

Groups (one environment each: they pin different diffusers / transformers versions)
  image   FLUX.1-dev editing, moving subjects, more applications, SD3   (default env name: ultraedit)
  video   Wan2.1 video editing                                           (ultraedit-video)
  audio   TangoFlux sound and F5-TTS speech editing                      (ultraedit-audio)
  3d      TRELLIS 3D editing; also clones TRELLIS at the pinned commit   (ultraedit-3d)
  eval        judges and metrics of evaluation/ (SPRITE, PIE-Bench)      (ultraedit-eval)
  eval-video  judges and metrics of evaluation/video/ (FiVE-Bench,
              NRVBench, IVEBench)                                         (ultraedit-eval-video)
              The evaluation groups only score outputs; the edits themselves are made in the image / video env.
              They skip Jupyter.

Options
  --platform rocm|cuda   GPU platform (default: detected; NVIDIA if nvidia-smi works, AMD if /dev/kfd exists)
  --rocm 6.4|7.1         AMD wheels: 6.4 = torch 2.8.0 (tested: MI250X, MI210), 7.1 = torch 2.10.0 (MI300X, MI355X).
                         Default 6.4, or 7.1 when an MI355X-class GPU (gfx950) is found.
  --cuda 12.8|12.6       NVIDIA wheels of torch 2.8.0 (default 12.8)
  --name NAME            name of the new conda env
  --prefix DIR           create the new conda env at DIR instead
  --current              install into the active Python environment (conda or venv) instead of creating one
  --python VERSION       Python of the new env (default 3.11, the tested version)
  --no-notebook          skip Jupyter (env/requirements/notebook.txt)
  --no-kernel            do not register a Jupyter kernel
  --trellis-dir DIR      (3d) where TRELLIS is cloned (default: <env>/src/TRELLIS)
  -h, --help             this help
EOF
}

die() { echo "install.sh: $*" >&2; exit 1; }
run() { echo "+ $*"; "$@"; }

# ------------------------------------------------------------------------------------------------------------ options
[[ $# -ge 1 ]] || { usage; exit 1; }
case "$1" in -h|--help) usage; exit 0 ;; esac
GROUP="$1"; shift
PLATFORM="" ROCM="" CUDA="12.8" NAME="" PREFIX="" CURRENT=0 PYVER="3.11" NOTEBOOK=1 KERNEL=1 TRELLIS_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --platform) PLATFORM="${2:?}"; shift 2 ;;
        --rocm) ROCM="${2:?}"; shift 2 ;;
        --cuda) CUDA="${2:?}"; shift 2 ;;
        --name) NAME="${2:?}"; shift 2 ;;
        --prefix) PREFIX="${2:?}"; shift 2 ;;
        --current) CURRENT=1; shift ;;
        --python) PYVER="${2:?}"; shift 2 ;;
        --no-notebook) NOTEBOOK=0; shift ;;
        --no-kernel) KERNEL=0; shift ;;
        --trellis-dir) TRELLIS_DIR="${2:?}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown option $1 (see --help)" ;;
    esac
done

# group -> requirement files, torch companions, default env name
case "$GROUP" in
    image) REQS=(image.txt); TORCH_EXTRA=(); DEFAULT_NAME=ultraedit ;;
    video) REQS=(video.txt); TORCH_EXTRA=(torchvision); DEFAULT_NAME=ultraedit-video ;;
    audio) REQS=(speech.txt audio.txt); TORCH_EXTRA=(torchaudio); DEFAULT_NAME=ultraedit-audio ;;
    3d|threed) GROUP=3d; REQS=(threed.txt); TORCH_EXTRA=(torchvision); DEFAULT_NAME=ultraedit-3d ;;
    # evaluation: two envs, because eval.txt and eval_video.txt pin different numpy / Pillow versions
    eval) REQS=(eval.txt); TORCH_EXTRA=(torchvision); DEFAULT_NAME=ultraedit-eval; NOTEBOOK=0 ;;
    eval-video|eval_video) GROUP=eval-video; REQS=(eval_video.txt); TORCH_EXTRA=(torchvision)
        DEFAULT_NAME=ultraedit-eval-video; NOTEBOOK=0 ;;
    *) die "unknown group '$GROUP' (image | video | audio | 3d | eval | eval-video)" ;;
esac
for f in "${REQS[@]}" notebook.txt; do [[ -f "$REQ/$f" ]] || die "missing $REQ/$f"; done
[[ -z "$NAME" && -z "$PREFIX" ]] && NAME="$DEFAULT_NAME"
[[ -n "$NAME" && -n "$PREFIX" ]] && die "give --name or --prefix, not both"

# ----------------------------------------------------------------------------------------------------------- platform
if [[ -z "$PLATFORM" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then PLATFORM=cuda
    elif [[ -e /dev/kfd ]]; then PLATFORM=rocm
    else die "no GPU found on this machine (a login node?); pass --platform rocm or --platform cuda" \
             "(and --rocm 7.1 for MI350X / MI355X)"; fi
    echo "Detected platform: $PLATFORM"
fi
case "$PLATFORM" in
    rocm)
        if [[ -z "$ROCM" ]]; then
            ROCM=6.4
            if grep -qs "gfx_target_version 905" /sys/class/kfd/kfd/topology/nodes/*/properties; then
                ROCM=7.1; echo "Found a gfx950 GPU (MI350X / MI355X): using the ROCm 7.1 wheels"
            elif ! grep -qs "gfx_target_version [1-9]" /sys/class/kfd/kfd/topology/nodes/*/properties; then
                echo "No AMD GPU visible here: using the ROCm 6.4 wheels (pass --rocm 7.1 for MI350X / MI355X)"
            fi
        fi
        case "$ROCM" in
            6.4) TORCH=2.8.0 VISION=0.23.0 LOCAL=+rocm6.4 ;;
            7.1) TORCH=2.10.0 VISION=0.25.0 LOCAL=+rocm7.1 ;;
            *) die "--rocm must be 6.4 or 7.1" ;;
        esac
        INDEX="https://download.pytorch.org/whl/rocm$ROCM" ;;
    cuda)
        case "$CUDA" in
            12.8|12.6) TORCH=2.8.0 VISION=0.23.0 LOCAL="" ;;
            *) die "--cuda must be 12.8 or 12.6" ;;
        esac
        INDEX="https://download.pytorch.org/whl/cu${CUDA/./}" ;;
    *) die "--platform must be rocm or cuda" ;;
esac
TORCH_PKGS=("torch==$TORCH$LOCAL")
for p in ${TORCH_EXTRA[@]+"${TORCH_EXTRA[@]}"}; do
    case "$p" in
        torchvision) TORCH_PKGS+=("torchvision==$VISION$LOCAL") ;;
        torchaudio) TORCH_PKGS+=("torchaudio==$TORCH$LOCAL") ;;
    esac
done

# -------------------------------------------------------------------------------------------------------- environment
export PYTHONNOUSERSITE=1          # keep packages from ~/.local out of the environment
CONDA_ENV=0
if [[ $CURRENT -eq 1 ]]; then
    PY="$(command -v python || command -v python3 || true)"
    [[ -n "$PY" ]] || die "no python in PATH"
    [[ -n "${CONDA_PREFIX:-}${VIRTUAL_ENV:-}" ]] || echo "Warning: no active conda env or venv; installing into $PY"
else
    CONDA="${CONDA_EXE:-$(command -v conda || true)}"
    [[ -n "$CONDA" ]] || die "conda not found (install Miniforge, or use --current inside a venv)"
    if [[ -n "$PREFIX" ]]; then
        [[ -e "$PREFIX" ]] && die "$PREFIX exists; remove it or choose another --prefix"
        TARGET=(-p "$PREFIX")
    else
        "$CONDA" run -n "$NAME" true >/dev/null 2>&1 && die "conda env '$NAME' exists; remove it or choose another --name"
        TARGET=(-n "$NAME")
    fi
    # conda-forge only: no Anaconda terms-of-service prompt in non-interactive installs
    run "$CONDA" create -y "${TARGET[@]}" --override-channels -c conda-forge "python=$PYVER" pip
    ENV_PREFIX="$("$CONDA" run "${TARGET[@]}" python -c 'import sys; print(sys.prefix)')"
    PY="$ENV_PREFIX/bin/python"
    CONDA_ENV=1
fi
ENV_PREFIX="$("$PY" -c 'import sys; print(sys.prefix)')"
KERNEL_NAME="${NAME:-$(basename "$ENV_PREFIX")}"
echo "Installing group '$GROUP' into $ENV_PREFIX ($PLATFORM, torch ${TORCH_PKGS[*]})"

PIP=("$PY" -m pip)
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
run "${PIP[@]}" install --upgrade pip

# 1. torch from the platform's index (PyPI has no ROCm wheels)
run "${PIP[@]}" install "${TORCH_PKGS[@]}" --index-url "$INDEX"
"${PIP[@]}" list --format=freeze | grep -iE '^(torch|torchvision|torchaudio)==' > "$TMP/torch.txt"

# 2. the group's pinned packages; the constraint keeps pip from replacing the platform's torch
REQ_ARGS=(); for f in "${REQS[@]}"; do REQ_ARGS+=(-r "$REQ/$f"); done
if [[ "$GROUP" == eval-video ]]; then
    # pyiqa (NIQE) declares transformers >= 5, but the judges need the pinned 4.57.1 (NIQE does not use transformers):
    # install everything else, then pyiqa without its dependency list
    PYIQA="$(grep -oiE 'pyiqa==[0-9][0-9a-z.]*' "$REQ/eval_video.txt" | head -n 1)"   # pinned line or header note
    PYIQA="${PYIQA:-pyiqa==0.1.16}"
    grep -viE '^pyiqa==' "$REQ/eval_video.txt" > "$TMP/eval_video.txt"
    REQ_ARGS=(-r "$TMP/eval_video.txt")
fi
run "${PIP[@]}" install "${REQ_ARGS[@]}" -c "$TMP/torch.txt"
if [[ "$GROUP" == audio ]]; then
    # f5-tts without its dependency list (gradio, bitsandbytes, ...); speech.txt has what inference imports
    run "${PIP[@]}" install --no-deps "f5-tts==1.1.22"
elif [[ "$GROUP" == eval-video ]]; then
    run "${PIP[@]}" install --no-deps "$PYIQA"
fi

# 3. this repository, editable (dependencies are already pinned above)
run "${PIP[@]}" install --no-deps -e "$REPO"

# 4. Jupyter (pinned in notebook.txt) without changing any other package installed so far
if [[ $NOTEBOOK -eq 1 ]]; then
    NB_PKGS="$(sed -n 's/^\([A-Za-z0-9_.-]*\)==.*/\1/p' "$REQ/notebook.txt" | paste -sd'|')"
    "${PIP[@]}" list --format=freeze | grep -viE "^(ultraedit|pip|setuptools|wheel|$NB_PKGS)==" > "$TMP/env.txt"
    run "${PIP[@]}" install -r "$REQ/notebook.txt" -c "$TMP/env.txt"
fi

# 5. TRELLIS code for the 3D editor (not a pip package; imported from TRELLIS_ROOT)
ENV_VARS=(PYTHONNOUSERSITE 1)
if [[ "$GROUP" == 3d ]]; then
    command -v git >/dev/null 2>&1 || die "git is needed to clone TRELLIS"
    COMMIT="$(sed -n 's/^TRELLIS_COMMIT = "\([0-9a-f]*\)".*/\1/p' "$REPO/ultraedit/threed/backbone.py")"
    URL="$(sed -n 's/^TRELLIS_URL = "\(.*\)".*/\1/p' "$REPO/ultraedit/threed/backbone.py")"
    [[ -n "$COMMIT" && -n "$URL" ]] || die "could not read TRELLIS_URL / TRELLIS_COMMIT from ultraedit/threed/backbone.py"
    TRELLIS_DIR="${TRELLIS_DIR:-$ENV_PREFIX/src/TRELLIS}"
    if [[ ! -d "$TRELLIS_DIR/.git" ]]; then
        run git clone --recursive "$URL" "$TRELLIS_DIR"
    fi
    run git -C "$TRELLIS_DIR" checkout -q "$COMMIT"
    run git -C "$TRELLIS_DIR" submodule update --init --recursive
    TRELLIS_DIR="$(cd "$TRELLIS_DIR" && pwd)"
    ENV_VARS+=(TRELLIS_ROOT "$TRELLIS_DIR")
fi

# 6. variables set on `conda activate` (new conda envs) and in the Jupyter kernel
if [[ $CONDA_ENV -eq 1 ]]; then
    VARS=(); for ((i = 0; i < ${#ENV_VARS[@]}; i += 2)); do VARS+=("${ENV_VARS[i]}=${ENV_VARS[i+1]}"); done
    echo "+ $CONDA env config vars set ${TARGET[*]} ${VARS[*]}"
    "$CONDA" env config vars set "${TARGET[@]}" "${VARS[@]}" >/dev/null
elif [[ "$GROUP" == 3d ]]; then
    echo "Set TRELLIS_ROOT in your shell (e.g. in the env's activation script):  export TRELLIS_ROOT=$TRELLIS_DIR"
fi
if [[ $NOTEBOOK -eq 1 && $KERNEL -eq 1 ]]; then
    KARGS=(); for ((i = 0; i < ${#ENV_VARS[@]}; i += 2)); do KARGS+=(--env "${ENV_VARS[i]}" "${ENV_VARS[i+1]}"); done
    run "$PY" -m ipykernel install --user --name "$KERNEL_NAME" --display-name "Python ($KERNEL_NAME)" "${KARGS[@]}"
fi

# 7. sanity check (imports, GPU, versions against env/requirements)
echo
if [[ "$GROUP" == 3d ]]; then export TRELLIS_ROOT="$TRELLIS_DIR"; fi
"$PY" "$REPO/env/check_install.py" --group "$GROUP" || true
echo
if [[ $CONDA_ENV -eq 1 ]]; then
    echo "Done. Activate with:  conda activate ${NAME:-$PREFIX}"
else
    echo "Done."
fi
if [[ "$GROUP" == image ]]; then
    echo "Model weights are downloaded on first use; to fetch them now: python env/download_models.py image sd3"
    echo "(sd3: Stable Diffusion 3 Medium, used only by notebook 03 and scripts/edit_sd3.py)"
elif [[ "$GROUP" == eval ]]; then
    echo "This env runs the judges and metrics of evaluation/ (see evaluation/README.md); the edits are made in the"
    echo "image env. Judge weights (about 86 GB): python env/download_models.py eval"
elif [[ "$GROUP" == eval-video ]]; then
    echo "This env runs the metrics of evaluation/video/ (see evaluation/video/README.md and"
    echo "env/requirements/eval_video.md for the benchmarks' own evaluation code); the edits are made in the video env."
    echo "Weights (about 222 GB; + 147 GB for the 72B judge): python env/download_models.py eval-video [eval-video-72b]"
else
    echo "Model weights are downloaded on first use; to fetch them now: python env/download_models.py $GROUP"
fi
