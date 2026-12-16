"""Sanity check of an UltraEdit environment: versions, GPU, imports per modality, pins, cached weights.

    python env/check_install.py                    # every group found in this environment
    python env/check_install.py --group image      # image | video | audio | 3d | eval | eval-video | all
    python env/check_install.py --models           # also check the Hugging Face cache for the weights

No model weights are loaded. Exit code 1 if a checked group fails to import or the GPU does not run.
"""
import argparse
import importlib
import importlib.metadata as md
import importlib.util
import os
import platform
import re
import subprocess
import sys
import time
import traceback

ENV_DIR = os.path.dirname(os.path.abspath(__file__))
REQ_DIR = os.path.join(ENV_DIR, "requirements")
REPO = os.path.dirname(ENV_DIR)

# group -> requirement files, a marker that tells whether the group is installed, modules / attributes to import
GROUPS = {
    "image": dict(
        reqs=["image.txt"],
        marker=lambda: _ver("diffusers", "").startswith("0.30."),
        imports=["diffusers:FluxPipeline", "diffusers:StableDiffusion3Pipeline",
                 "transformers:CLIPSegForImageSegmentation", "ultraedit.image:edit", "ultraedit.apps.move",
                 "ultraedit.apps.sequential", "ultraedit.sd3:edit"]),
    "video": dict(
        reqs=["video.txt"],
        marker=lambda: _has("ftfy") and _has("imageio_ffmpeg") and _ver("diffusers", "0").split(".")[:2] >= ["0", "33"],
        imports=["diffusers:WanPipeline", "diffusers:AutoencoderKLWan", "ftfy", "imageio", "imageio_ffmpeg",
                 "ultraedit.video:edit_video"]),
    "audio": dict(
        reqs=["speech.txt", "audio.txt"],
        marker=lambda: _has("f5_tts") or _has("librosa"),
        imports=["diffusers:AutoencoderOobleck", "diffusers:FluxTransformer2DModel", "librosa", "soundfile", "soxr",
                 "ultraedit.audio:edit_sound", "torchaudio", "vocos:Vocos", "f5_tts.model:DiT",
                 "transformers:Wav2Vec2ForCTC", "ultraedit.speech:edit_speech"]),
    "3d": dict(
        reqs=["threed.txt"],
        marker=lambda: _has("utils3d"),
        imports=["transformers:CLIPTextModel", "trimesh", "plyfile", "utils3d", "easydict",
                 "ultraedit.threed:edit"]),
    # evaluation/ (scores outputs made in the image / video env); the scripts import `evaluation` from the repository
    "eval": dict(
        reqs=["eval.txt"],
        marker=lambda: _has("qwen_vl_utils") and not _has("pyiqa"),
        imports=["transformers:Qwen2_5_VLForConditionalGeneration", "transformers:CLIPSegForImageSegmentation",
                 "qwen_vl_utils", "requests", "anthropic", "evaluation.benchmarks", "evaluation.qwen_judge",
                 "evaluation.background", "evaluation.api_judge", "evaluation.summarize"]),
    "eval-video": dict(
        reqs=["eval_video.txt"],
        marker=lambda: _has("pyiqa") and _has("decord"),
        imports=["transformers:Qwen2_5_VLForConditionalGeneration", "transformers:Qwen3VLForConditionalGeneration",
                 "transformers:Sam2VideoModel", "transformers:AutoModelForZeroShotObjectDetection",
                 "transformers:CLIPModel", "qwen_vl_utils", "decord", "av", "timm", "lpips", "torchmetrics", "pyiqa",
                 "omegaconf", "cv2", "skimage", "pandas", "imageio_ffmpeg", "anthropic",
                 "evaluation.video.benchmarks", "evaluation.video.background", "evaluation.video.action_success",
                 "evaluation.video.vefx_reward", "evaluation.video.five_official", "evaluation.video.nrv_official",
                 "evaluation.video.api_judge", "evaluation.video.summarize"]),
}
EVAL_GROUPS = ("eval", "eval-video")   # no Jupyter in these envs
TESTED_TORCH = {"2.8.0+rocm6.4": "AMD ROCm 6.4 wheels (tested on MI250X and MI210)",
                "2.10.0+rocm7.1": "AMD MI300X / MI355X wheels", "2.8.0": "NVIDIA wheels (cu126 / cu128)"}

NOTEBOOK_REQS = "notebook.txt"   # Jupyter, the same pins for every group (optional: warnings only)
TRACEBACK = False

FAILS = []


def _has(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def _ver(dist, default=None):
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return default


def _norm(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def ok(msg):
    print(f"  ok    {msg}")


def warn(msg):
    print(f"  WARN  {msg}")


def fail(msg):
    print(f"  FAIL  {msg}")
    FAILS.append(msg)


def section(title):
    print(f"\n== {title}")


def check_system():
    section("Python and torch")
    print(f"  python {platform.python_version()} ({sys.executable})")
    user_site = _user_site()
    if not os.environ.get("PYTHONNOUSERSITE") and os.path.isdir(user_site) and os.listdir(user_site):
        warn(f"PYTHONNOUSERSITE is not set: packages in {user_site} can shadow the environment's")
    try:
        import torch
    except Exception as e:
        fail(f"import torch: {e!r}")
        return None
    base = torch.__version__.split("+")[0]
    key = torch.__version__ if torch.version.hip else base
    print(f"  torch {torch.__version__}  hip={torch.version.hip}  cuda={torch.version.cuda}")
    if key in TESTED_TORCH:
        ok(f"tested torch build: {TESTED_TORCH[key]}")
    else:
        warn("untested torch version (tested: 2.8.0+rocm6.4, 2.10.0+rocm7.1, 2.8.0 CUDA)")
    if torch.version.hip is None and torch.version.cuda is None:
        warn("CPU-only torch build: editing needs a GPU torch (see env/README.md)")
    return torch


def _user_site():
    import site
    return site.getusersitepackages()


def check_gpu(torch, run_kernels):
    section("GPU")
    if not torch.cuda.is_available():
        warn("no GPU visible to torch (editing and the judges need one)")
        if torch.version.hip and not os.path.exists("/dev/kfd"):
            warn("/dev/kfd not found: no ROCm driver on this machine")
        return
    kind = "ROCm/HIP" if torch.version.hip else "CUDA"
    arch_list = torch.cuda.get_arch_list()
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        arch = getattr(p, "gcnArchName", "") or f"sm_{p.major}{p.minor}"
        print(f"  [{i}] {p.name}  {arch}  {p.total_memory / 2**30:.0f} GB  ({kind})")
        base = arch.split(":")[0]
        if arch_list and base not in arch_list and not any(a.startswith(base) for a in arch_list):
            fail(f"this torch build has no kernels for {base} (built for {', '.join(arch_list)}); "
                 + ("use `--rocm 7.1` for gfx950" if torch.version.hip else "use another CUDA wheel"))
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "MIOPEN_USER_DB_PATH"):
        if os.environ.get(var):
            print(f"  {var}={os.environ[var]}")
    if not run_kernels:
        return
    try:
        t = time.time()
        a = torch.randn(1024, 1024, device="cuda")
        err = (a @ a.T - (a.double() @ a.double().T).float()).abs().max().item()
        torch.cuda.synchronize()
        (ok if err < 1e-2 else fail)(f"float32 matmul on GPU 0 (max err {err:.1e}, {time.time() - t:.1f} s)")
    except Exception as e:
        fail(f"GPU kernel failed: {e!r}")
        return
    sdpa_probe(torch)


def sdpa_probe(torch):
    """torch 2.8 on ROCm computes scaled_dot_product_attention wrongly when k and v have different strides.
    The editors make q, k, v contiguous, so they are not affected; this only reports whether the bug is present."""
    import torch.nn.functional as F
    try:
        g = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn(1, 1024, 8, 128, device="cuda", dtype=torch.bfloat16, generator=g).transpose(1, 2)
        v = torch.randn(1, 8, 1024, 128, device="cuda", dtype=torch.bfloat16, generator=g)
        ref = torch.softmax(q.float() @ k.float().transpose(-1, -2) / 128 ** 0.5, -1) @ v.float()
        e_mixed = (F.scaled_dot_product_attention(q, k, v).float() - ref).abs().max().item()
        e_contig = (F.scaled_dot_product_attention(q, k.contiguous(), v).float() - ref).abs().max().item()
        if e_mixed > 10 * max(e_contig, 1e-2):
            print(f"  info  SDPA with differently strided k / v is wrong here (err {e_mixed:.2f} vs {e_contig:.3f} "
                  "contiguous); the release code works around it (contiguous q, k, v or eager attention)")
        else:
            ok(f"SDPA with differently strided k / v is correct here (err {e_mixed:.3f})")
    except Exception as e:
        warn(f"SDPA probe failed: {e!r}")


def requirement_pins(files):
    pins = {}
    for f in files:
        path = os.path.join(REQ_DIR, f)
        if not os.path.exists(path):
            continue
        for line in open(path):
            line = line.split("#", 1)[0].strip()
            m = re.match(r"^([A-Za-z0-9_.\-]+)\s*==\s*([^\s;]+)$", line)
            if m:
                pins[_norm(m.group(1))] = m.group(2)
            elif re.match(r"^[A-Za-z0-9_.\-]+", line):
                pins.setdefault(_norm(re.match(r"^[A-Za-z0-9_.\-]+", line).group(0)), None)
    return pins


def check_group(name, spec):
    section(f"group {name}")
    if name in EVAL_GROUPS and REPO not in sys.path:
        sys.path.insert(0, REPO)
    for item in spec["imports"]:
        mod, _, attr = item.partition(":")
        t = time.time()
        try:
            m = importlib.import_module(mod)
            if attr:
                getattr(m, attr)
            ok(f"import {mod}{'.' + attr if attr else ''} ({time.time() - t:.1f} s)")
        except Exception as e:
            fail(f"import {mod}{'.' + attr if attr else ''}: {type(e).__name__}: {e}")
            if TRACEBACK:
                traceback.print_exc()
    pins = requirement_pins(spec["reqs"])
    wrong, missing = [], []
    for dist, want in sorted(pins.items()):
        have = _ver(dist)
        if have is None:
            missing.append(dist)
        elif want and have != want:
            wrong.append(f"{dist} {have} (pinned {want})")
    if missing:
        fail(f"not installed: {', '.join(missing)}")
    if wrong:
        warn(f"versions differ from env/requirements: {'; '.join(wrong)}")
    if not missing and not wrong:
        ok(f"{len(pins)} packages of {', '.join(f for f in spec['reqs'] if os.path.exists(os.path.join(REQ_DIR, f)))} "
           "match the pinned versions")
    if name not in EVAL_GROUPS:
        check_notebook_pins()
    if name == "audio":
        have = _ver("f5-tts")
        (ok if have == "1.1.22" else fail)(f"f5-tts {have} (pinned 1.1.22, installed with --no-deps)")
    if name == "video":
        try:
            import imageio_ffmpeg
            ok(f"ffmpeg binary {imageio_ffmpeg.get_ffmpeg_exe()}")
        except Exception as e:
            fail(f"ffmpeg binary of imageio-ffmpeg: {e!r}")
    if name == "3d":
        check_trellis()
    if name == "eval-video":
        have = _ver("pyiqa")
        (ok if have else fail)(f"pyiqa {have} (installed with --no-deps, see env/requirements/eval_video.md)")


def check_notebook_pins():
    pins = requirement_pins([NOTEBOOK_REQS])
    missing = [d for d in sorted(pins) if _ver(d) is None]
    wrong = [f"{d} {_ver(d)} (pinned {w})" for d, w in sorted(pins.items()) if w and _ver(d) not in (None, w)]
    if missing:
        warn(f"not installed (only needed for the notebooks, see {NOTEBOOK_REQS}): {', '.join(missing)}")
    if wrong:
        warn(f"notebook packages differ from {NOTEBOOK_REQS}: {'; '.join(wrong)}")
    if not missing and not wrong:
        ok(f"{len(pins)} notebook packages match {NOTEBOOK_REQS}")


def check_trellis():
    from ultraedit.threed import TRELLIS_COMMIT, import_trellis
    root = os.environ.get("TRELLIS_ROOT")
    if not root:
        fail("TRELLIS_ROOT is not set (clone TRELLIS at the pinned commit, see env/requirements/threed.md)")
        return
    try:
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        head = ""
    if head == TRELLIS_COMMIT:
        ok(f"TRELLIS_ROOT={root} at the pinned commit {head[:8]}")
    else:
        warn(f"TRELLIS_ROOT={root} is at {head[:8] or '?'}, expected {TRELLIS_COMMIT[:8]}")
    try:
        import_trellis(root)
        ok("TRELLIS models / modules import (pure-PyTorch backend)")
    except Exception as e:
        fail(f"import TRELLIS from {root}: {type(e).__name__}: {e}")


def check_models(groups):
    section("model weights in the Hugging Face cache")
    sys.path.insert(0, ENV_DIR)
    import fnmatch

    from download_models import IGNORE, MODELS
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    print(f"  cache: {HF_HUB_CACHE}")
    wanted = (set(groups) | ({"sd3"} if "image" in groups else set())
              | ({"eval-video-72b"} if "eval-video" in groups else set()))
    for g in [g for g in MODELS if g in wanted]:
        for repo, kind, patterns, gb, note in MODELS[g]:
            try:
                root = snapshot_download(repo, repo_type=kind, allow_patterns=patterns, local_files_only=True)
                files = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs]
                files = [f for f in files if not any(fnmatch.fnmatch(f, p) for p in IGNORE.get(repo, []))
                         and (patterns is None or any(fnmatch.fnmatch(f, p) for p in patterns))]
                optional = {"*.txt", "*.jinja"}   # tokenizer / chat-template files that only some repositories have
                lacking = [p for p in (patterns or ["*"])
                           if p not in optional and not any(fnmatch.fnmatch(f, p) for f in files)]
                if lacking:
                    warn(f"{repo}: partly cached, nothing matches {lacking}")
                else:
                    ok(f"{repo} ({len(files)} files)")
            except Exception:
                warn(f"{repo}: not cached (~{gb} GB; downloaded on first use or with env/download_models.py {g})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="auto", choices=["auto", "all", "image", "video", "audio", "3d", "threed",
                                                        "eval", "eval-video", "eval_video"])
    ap.add_argument("--models", action="store_true", help="check the Hugging Face cache for the group's weights")
    ap.add_argument("--no-gpu-test", action="store_true", help="do not run kernels on the GPU")
    ap.add_argument("--traceback", action="store_true", help="print the traceback of failed imports")
    args = ap.parse_args()
    global TRACEBACK
    TRACEBACK = args.traceback
    group = {"threed": "3d", "eval_video": "eval-video"}.get(args.group, args.group)

    section("ultraedit")   # imported before torch, as in the scripts
    try:
        import ultraedit
        ok(f"ultraedit from {os.path.dirname(ultraedit.__file__)}")
        cfg = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        (ok if cfg else fail)(f"CUBLAS_WORKSPACE_CONFIG={cfg} (set by `import ultraedit`, deterministic BLAS)")
    except Exception as e:
        fail(f"import ultraedit: {e!r} (run `pip install -e .` in the repository)")

    torch = check_system()
    if torch is not None:
        check_gpu(torch, not args.no_gpu_test)

    if group == "auto":
        groups = [g for g, s in GROUPS.items() if s["marker"]()]
        print(f"\nGroups found in this environment: {', '.join(groups) or 'none'}")
    else:
        groups = list(GROUPS) if group == "all" else [group]
    for g in groups:
        check_group(g, GROUPS[g])
    if args.models:
        check_models(groups)

    print()
    if FAILS:
        print(f"{len(FAILS)} problem(s):")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
