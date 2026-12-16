"""Versions the video evaluation is pinned to: Hugging Face model revisions, the official evaluation code (SHA-256 of
the files the scripts import), CoTracker3 (torch.hub commit and checkpoint), and small helpers shared by the scripts.

A file that differs from its pinned hash stops the evaluation unless --allow-other-code is given.
"""
import hashlib
import os
import tempfile

# Hugging Face model revisions (commit hashes)
HF_REVISIONS = {
    "Qwen/Qwen2.5-VL-7B-Instruct": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    "Qwen/Qwen2.5-VL-32B-Instruct": "7cfb30d71a1f4f49a57592323337a4a4727301da",
    "Qwen/Qwen2.5-VL-72B-Instruct": "89c86200743eec961a297729e7990e8f2ddbc4c5",
    "Qwen/Qwen3-VL-32B-Instruct": "0cfaf48183f594c314753d30a4c4974bc75f3ccb",
    "viskoplatform/VEFX-Reward-32B": "b3abce1e6b69b3b7d097fcabc9f6f3d724c1ca50",
    "IDEA-Research/grounding-dino-base": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "facebook/sam2.1-hiera-large": "665f8e2ad61cf5f53d65644ff27c8ee525124610",
    # loaded inside FiVE-Bench's / NRVBench's code (torchmetrics CLIPScore), not pinned by the scripts:
    "openai/clip-vit-large-patch14": "32bd64288804d66eefd0ccbe215aa642df71cc41",
}

# official evaluation code (SHA-256 of the files the scripts import or copy)
FIVE_COMMIT = "dd675bd"                       # github.com/MinghanLi/FiVE-Bench
FIVE_CODE_SHA256 = {
    "evaluation/evaluate.py": "213c319277b437e4adb2611f9abdcd786bfd5415c937d63332be42f4e874e12c",
    "evaluation/metrics_calculator.py": "340472357073428553bd42c7516365fecbd549c395aa10f7fc31aa7dd4641d3b",
    "config.yaml": "93b31f0aae3a0281eb2a8363deec6b9aefd03448f500be0e89f2c8cdf5ade64c",
    "files/inference_iqa.py": "f508e3fff184c878512db55d2e75e2854e18ac57924d5e538f591881a98d5a4f",
}
NRV_CODE_URL = "https://anonymous.4open.science/r/NRVBench-755D"
NRV_CODE_SHA256 = {
    "evaluate_NR_V1.py": "073ffe68940b0b2e9eeb8bbba6e246d7739a204b3a196bf7f02e70e512034dd5",
    "metrics_calculator_NR_V0.py": "adc71fe0b06848b8363170c21867da485e610e11e6c38227f8c21f39a06994f0",
    "config_template.yaml": "d70abcb954d951aa6528ef6dee58ae1d1f6b792cf388ef57241cb8562f1954dd",
}
VEFX_COMMIT = "a824377"                       # github.com/Visko-Platform/VEFX-Bench
VEFX_CODE_SHA256 = {
    "vefx_reward/inference.py": "af18efb351f440c347e017bc8dd9da408fbcea97ecb044941682648a6ace55a7",
    "vefx_reward/model.py": "09602235e35932af92eaf3ca9764909c2ec8e1dbbc81c8f00a41566e87cf1e9c",
    "vefx_reward/vision_process.py": "f959b3ec4045b1a2bd010e52b0fb6c58e9878ffcf48d9aa0682b947f3bf07a5d",
    "vefx_reward/prompt_template.py": "26950dbc9c36ad83d0e57ca8dfa0f56f2e8a156fb7f4c6d4c550ad3d5f7c07ea",
}

# CoTracker3 (motion fidelity in FiVE-Bench's and NRVBench's evaluations)
COTRACKER_COMMIT = "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
COTRACKER_HUB = f"facebookresearch/co-tracker:{COTRACKER_COMMIT}"
COTRACKER_CODE_GIT_BLOBS = {                  # git blob hashes of the files at that commit
    "hubconf.py": "e8365279946241259b1b3ce5fdd7454043faf043",
    "cotracker/predictor.py": "da7e7aba1c4ad988a111c2c81bb492de966a375e",
    "cotracker/models/core/cotracker/cotracker3_offline.py": "01990373612a7440ac6147acf5efd7f24e4dd5e2",
}
COTRACKER_CKPT_SHA256 = "2670d4562ed69326dda775a26e54883925cd11b6fc9b24cb7aa9f8078bce7834"   # scaled_offline.pth


def revision(model_id):
    return HF_REVISIONS.get(model_id)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_sha1(path):
    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_files(folder, table, what, allow_other, digest=sha256_file):
    """Raise SystemExit if a pinned file is missing or (unless allow_other) differs from its hash."""
    bad = []
    for rel, h in table.items():
        p = os.path.join(folder, rel)
        if not os.path.isfile(p):
            raise SystemExit(f"{what}: {p} not found")
        if digest(p) != h:
            bad.append(rel)
    if bad and not allow_other:
        raise SystemExit(f"{what} in {folder} differs from the pinned version ({', '.join(bad)}); "
                         f"pass --allow-other-code to run it anyway")
    if bad:
        print(f"warning: {what}: {', '.join(bad)} differ from the pinned version (--allow-other-code)", flush=True)


def torch_hub_dir():
    """torch.hub's cache folder without importing torch: $TORCH_HOME/hub, else ~/.cache/torch/hub."""
    home = os.environ.get("TORCH_HOME") or os.path.join(os.environ.get("XDG_CACHE_HOME", "~/.cache"), "torch")
    return os.path.join(os.path.expanduser(home), "hub")


def default_cotracker_code():
    """Where torch.hub.load(COTRACKER_HUB, ...) puts the code (the folder of a 'main' download is accepted if its
    files match the pinned commit)."""
    hub = torch_hub_dir()
    pinned = os.path.join(hub, f"facebookresearch_co-tracker_{COTRACKER_COMMIT}")
    main = os.path.join(hub, "facebookresearch_co-tracker_main")
    return pinned if os.path.isdir(pinned) or not os.path.isdir(main) else main


def check_cotracker(code, ckpt, allow_other):
    check_files(code, COTRACKER_CODE_GIT_BLOBS, f"CoTracker3 code (commit {COTRACKER_COMMIT[:7]})", allow_other,
                digest=git_blob_sha1)
    if not os.path.isfile(ckpt):
        raise SystemExit(f"CoTracker3 checkpoint {ckpt} not found")
    if sha256_file(ckpt) != COTRACKER_CKPT_SHA256:
        if not allow_other:
            raise SystemExit(f"{ckpt} differs from the pinned scaled_offline.pth; pass --allow-other-code to use it")
        print(f"warning: {ckpt} differs from the pinned checkpoint (--allow-other-code)", flush=True)


def private_ffmpeg_on_path():
    """Put imageio-ffmpeg's binary first on PATH as `ffmpeg`, from a new private temporary folder (the official code
    calls `ffmpeg` by name)."""
    import imageio_ffmpeg
    d = tempfile.mkdtemp(prefix="ffmpeg-bin-")
    os.symlink(imageio_ffmpeg.get_ffmpeg_exe(), os.path.join(d, "ffmpeg"))
    os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
    return d


def pin_qwen_vl(module):
    """Make the official code load Qwen2.5-VL weights and processors at the pinned revisions: wraps
    Qwen2_5_VLForConditionalGeneration.from_pretrained (transformers) and the module's AutoProcessor."""
    import transformers
    for cls in (transformers.Qwen2_5_VLForConditionalGeneration,):
        orig = cls.from_pretrained.__func__

        def wrapped(c, model_id, *a, _orig=orig, **kw):
            if revision(model_id) and "revision" not in kw:
                kw["revision"] = revision(model_id)
            return _orig(c, model_id, *a, **kw)
        cls.from_pretrained = classmethod(wrapped)
    if hasattr(module, "AutoProcessor"):
        base = module.AutoProcessor

        class PinnedAutoProcessor:
            @staticmethod
            def from_pretrained(model_id, *a, **kw):
                if revision(model_id) and "revision" not in kw:
                    kw["revision"] = revision(model_id)
                return base.from_pretrained(model_id, *a, **kw)
        module.AutoProcessor = PinnedAutoProcessor
