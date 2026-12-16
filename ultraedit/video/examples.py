"""The video examples (examples/video/cases.yaml): case reading, clip fetching, and running a case.

The lossless example clips (`examples/video/clips/*.mkv`, about 120 MB) are not part of the git repository. They are
in the Hugging Face dataset Oshikaka/SPRITE (folder ultraedit_examples/video/). The dataset is gated with automatic
approval: accept its terms once on https://huggingface.co/datasets/Oshikaka/SPRITE, then log in (`huggingface-cli login`
or the HF_TOKEN environment variable). `fetch_clips()` downloads
missing clips into examples/video/clips/ and checks their SHA-256. Without network access, point ULTRAEDIT_VIDEO_CLIPS to a
folder that already holds the <clip>.mkv files (ULTRAEDIT_VIDEO_CLIPS).
"""
import hashlib
import os
import shutil

import numpy as np

from .editor import edit_video
from .io import read_frames

EXAMPLES = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../examples/video"))
HF_REPO = "Oshikaka/SPRITE"
HF_FOLDER = "ultraedit_examples/video"


def _load(path=None):
    import yaml
    path = path or os.path.join(EXAMPLES, "cases.yaml")
    with open(path) as f:
        return yaml.safe_load(f), os.path.dirname(os.path.abspath(path))


def read_cases(path=None):
    """{case name: dict(clip, frames_path, source, source_prompt, subject, subject_target, target_prompt, seed,
    scale_back, label, show)}; clip fields are merged into each case; `label` = figure label, `show` = frame indices
    to display."""
    y, root = _load(path)
    clips = {c["name"]: c for c in y["clips"]}
    cases = {}
    for c in y["cases"]:
        clip = clips[c["clip"]]
        case = dict(clip=clip["name"], frames_path=os.path.join(root, clip["file"]), source=clip.get("source"),
                    generated=clip.get("generated"), source_prompt=clip["source_prompt"], subject=clip["subject"],
                    seed=0, scale_back="once")
        case.update({k: v for k, v in c.items() if k != "clip"})
        case.setdefault("subject_target", case["subject"])
        cases[c["name"]] = case
    return cases


def frames_sha256(frames):
    return hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _download(name, dst, local_dir=None):
    local_dir = local_dir or os.environ.get("ULTRAEDIT_VIDEO_CLIPS")
    if local_dir:
        src = os.path.join(local_dir, name)
        if not os.path.exists(src):
            raise FileNotFoundError(f"{src} not found (local clip folder)")
    else:
        try:
            from huggingface_hub import hf_hub_download
            src = hf_hub_download(repo_id=HF_REPO, repo_type="dataset", filename=f"{HF_FOLDER}/{name}")
        except Exception as e:
            raise RuntimeError(
                f"Could not download {HF_FOLDER}/{name} from the Hugging Face dataset {HF_REPO}. The dataset is gated "
                f"(approval is automatic): accept its terms on https://huggingface.co/datasets/{HF_REPO}, then log in "
                f"with `huggingface-cli login` or set HF_TOKEN (or set ULTRAEDIT_VIDEO_CLIPS to a folder with the clips). "
                f"Error: {e!r}") from e
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst + ".part")
    os.replace(dst + ".part", dst)


def fetch_clips(names=None, path=None, local_dir=None, check_frames=False):
    """Make sure the example clips are in examples/video/clips/, downloading missing ones from the HF dataset (or
    copying them from `local_dir` / ULTRAEDIT_VIDEO_CLIPS). Checks the file SHA-256 for download integrity (and, with check_frames,
    the SHA-256 of the decoded frames). Returns {clip name: file path}."""
    y, root = _load(path)
    if isinstance(names, str):
        names = [names]
    if names is not None:
        unknown = set(names) - {c["name"] for c in y["clips"]}
        if unknown:
            raise KeyError(f"unknown clip(s) {sorted(unknown)}")
    out = {}
    for c in y["clips"]:
        if names is not None and c["name"] not in names:
            continue
        fp = os.path.join(root, c["file"])
        if not os.path.exists(fp):
            _download(os.path.basename(fp), fp, local_dir)
        if file_sha256(fp) != c["file_sha256"]:
            raise ValueError(f"{fp}: SHA-256 differs from cases.yaml; delete it and fetch again")
        if check_frames:
            fr = read_frames(fp)
            if fr.shape[0] != c["frames"] or frames_sha256(fr) != c["frames_sha256"]:
                raise ValueError(f"{fp}: decoded frames fail the integrity check (shape {fr.shape})")
        out[c["name"]] = fp
    return out


def edit_case(editor, case, seed=None, scale_back=None, frames=None, latent=None):
    """Run one example case (a dict from `read_cases`); `seed` / `scale_back` override the case's values."""
    frames = read_frames(case["frames_path"]) if frames is None else frames
    return edit_video(editor, frames, case["source_prompt"], case["target_prompt"], case["subject"],
                      case.get("subject_target"), seed=case["seed"] if seed is None else seed,
                      scale_back=case["scale_back"] if scale_back is None else scale_back, latent=latent)
