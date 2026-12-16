"""Download the model weights (and the example video clips) that UltraEdit uses into the Hugging Face cache.

    python env/download_models.py --list                 # what each group needs, with sizes
    python env/download_models.py image                  # FLUX.1-dev + CLIPSeg (notebooks 01, 02)
    python env/download_models.py image sd3              # + Stable Diffusion 3 Medium (notebook 03)
    python env/download_models.py image sd3 video audio 3d     # = all (the editors)
    python env/download_models.py eval                   # judges / metrics of evaluation/ (SPRITE, PIE-Bench)
    python env/download_models.py eval-video [eval-video-72b]   # judges / metrics of evaluation/video/

The code downloads the same files on first use; this script is for machines whose GPU nodes have no internet:
run it once on a node with internet (same HF_HOME), then set HF_HUB_OFFLINE=1 on the GPU nodes.
Gated repositories: accept the terms on the model page, then `huggingface-cli login` (or set HF_TOKEN).
"""
import argparse
import sys

# group -> [(repo id, repo type, allow_patterns or None for the whole repo, approximate size in GB, note)]
MODELS = {
    "image": [
        ("black-forest-labs/FLUX.1-dev", "model",
         ["model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*", "tokenizer_2/*",
          "transformer/*", "vae/*"], 33.7, "gated: accept the license on the model page"),
        ("CIDAS/clipseg-rd64-refined", "model", ["*.json", "*.txt", "model.safetensors"], 0.6,
         "CLIPSeg, moving subjects"),
    ],
    "sd3": [
        ("stabilityai/stable-diffusion-3-medium-diffusers", "model",
         ["model_index.json", "scheduler/*", "text_encoder/*", "text_encoder_2/*", "text_encoder_3/*", "tokenizer/*",
          "tokenizer_2/*", "tokenizer_3/*", "transformer/*", "vae/*"], 15.5,
         "gated: accept the license on the model page; fp16 duplicates are skipped"),
    ],
    "video": [
        ("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "model",
         ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"], 28.9, ""),
        ("Oshikaka/SPRITE", "dataset", ["ultraedit_examples/video/*"], 0.12,
         "example clips; gated, automatic approval"),
    ],
    "audio": [
        ("declare-lab/TangoFlux", "model", None, 4.1, "sound"),
        ("google/flan-t5-large", "model", ["*.json", "spiece.model"], 0.003,
         "tokenizer and config only (the T5 weights are in TangoFlux)"),
        ("SWivid/F5-TTS", "model", ["F5TTS_v1_Base/model_1250000.safetensors", "F5TTS_v1_Base/vocab.txt"], 1.35,
         "speech"),
        ("charactr/vocos-mel-24khz", "model", ["config.yaml", "pytorch_model.bin"], 0.05, "speech vocoder"),
        ("facebook/wav2vec2-base-960h", "model", ["*.json", "model.safetensors"], 0.38, "speech forced alignment"),
    ],
    "3d": [
        ("microsoft/TRELLIS-text-xlarge", "model",
         ["pipeline.json", "ckpts/ss_flow_txt_dit_XL_16l8_fp16.*", "ckpts/slat_flow_txt_dit_XL_64l8p2_fp16.*"], 4.1,
         "flow models"),
        ("microsoft/TRELLIS-image-large", "model",
         ["ckpts/ss_dec_conv3d_16l8_fp16.*", "ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16.*",
          "ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.*"], 0.5, "three decoders only"),
        ("openai/clip-vit-large-patch14", "model", ["*.json", "*.txt", "model.safetensors"], 1.7, "text encoder"),
    ],
}
QWEN = ["*.json", "*.safetensors", "*.txt", "*.jinja"]   # config, weights, tokenizer, chat template
MODELS.update({
    "eval": [
        ("Qwen/Qwen2.5-VL-7B-Instruct", "model", QWEN, 16.6, "judge (qwen_judge.py --model 7b)"),
        ("Qwen/Qwen2.5-VL-32B-Instruct", "model", QWEN, 68.3, "judge (qwen_judge.py --model 32b), 2 x 64 GB GPUs"),
        ("CIDAS/clipseg-rd64-refined", "model", ["*.json", "*.txt", "model.safetensors"], 0.6,
         "subject mask of background.py"),
        ("Oshikaka/SPRITE", "dataset", ["edits.jsonl", "images.jsonl", "README.md", "images/*"], 0.1,
         "the SPRITE benchmark; gated, automatic approval"),
    ],
    "eval-video": [
        ("Qwen/Qwen2.5-VL-7B-Instruct", "model", QWEN, 16.6, "FiVE-Acc; NRVBench judge"),
        ("Qwen/Qwen2.5-VL-32B-Instruct", "model", QWEN, 68.3, "NRVBench judge, 2 x 64 GB GPUs"),
        ("Qwen/Qwen3-VL-32B-Instruct", "model", QWEN, 66.7, "action success (IVEBench), 2 x 64 GB GPUs"),
        ("viskoplatform/VEFX-Reward-32B", "model", QWEN, 66.7, "instruction following (IVEBench), 2 x 64 GB GPUs"),
        ("IDEA-Research/grounding-dino-base", "model", ["*.json", "*.txt", "model.safetensors"], 0.9,
         "subject tracking for background PSNR"),
        ("facebook/sam2.1-hiera-large", "model", ["*.json", "model.safetensors"], 0.9,
         "subject tracking for background PSNR"),
        ("openai/clip-vit-large-patch14", "model", ["*.json", "*.txt", "model.safetensors"], 1.7,
         "CLIP scores of the official evaluations"),
    ],
    "eval-video-72b": [
        ("Qwen/Qwen2.5-VL-72B-Instruct", "model", QWEN, 146.8, "NRVBench's largest judge, 4 x 64 GB GPUs"),
    ],
})
EDITING = ["image", "sd3", "video", "audio", "3d"]
IGNORE = {"stabilityai/stable-diffusion-3-medium-diffusers": ["*.fp16*"]}   # diffusers loads the non-variant files
ALIASES = {"threed": "3d", "sound": "audio", "speech": "audio", "eval_video": "eval-video",
           "eval_video_72b": "eval-video-72b"}


def entries(groups):
    """(group, entry) of each repository once (eval and eval-video share the Qwen2.5-VL judges)."""
    seen = set()
    for g in groups:
        for e in MODELS[g]:
            if e[0] not in seen:
                seen.add(e[0])
                yield g, e


def show(groups, online):
    total = 0.0
    if online:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import filter_repo_objects
        api = HfApi()
    for g, (repo, kind, patterns, gb, note) in entries(groups):
        size = f"~{gb:.2f} GB" if gb < 1 else f"~{gb:.1f} GB"
        if online:
            try:
                files = [f for f in api.list_repo_tree(repo, repo_type=kind, recursive=True) if hasattr(f, "size")]
                keep = set(filter_repo_objects([f.path for f in files], allow_patterns=patterns,
                                               ignore_patterns=IGNORE.get(repo)))
                gb = sum(f.size for f in files if f.path in keep) / 1e9
                size = f"{gb:.2f} GB ({len(keep)} files)"
            except Exception as e:  # gated repo without access, no internet, ...
                size += f" (could not list: {type(e).__name__})"
        total += gb
        print(f"  {g:14s} {kind:8s} {repo:48s} {size:24s} {note}")
    print(f"  total ~{total:.1f} GB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="*", help="image | sd3 | video | audio | 3d | all (= these five, the default) | "
                    "eval | eval-video | eval-video-72b")
    ap.add_argument("--list", action="store_true", help="only print what would be downloaded")
    ap.add_argument("--online-sizes", action="store_true", help="with --list: query the exact sizes from the Hub")
    args = ap.parse_args()
    groups = [ALIASES.get(g, g) for g in (args.groups or ["all"])]
    if "all" in groups:
        groups = [g for g in groups if g != "all"] + EDITING
    bad = [g for g in groups if g not in MODELS]
    if bad:
        sys.exit(f"unknown group(s) {bad}; choose from {list(MODELS)} or all")
    groups = list(dict.fromkeys(groups))
    show(groups, args.online_sizes)
    if args.list:
        return
    from huggingface_hub import snapshot_download
    failed = []
    for g, (repo, kind, patterns, gb, note) in entries(groups):
        print(f"\n[{g}] {repo}")
        try:
            path = snapshot_download(repo, repo_type=kind, allow_patterns=patterns, ignore_patterns=IGNORE.get(repo))
            print(f"  -> {path}")
        except Exception as e:
            print(f"  FAILED: {e!r}")
            if "gated" in note:
                print(f"  Accept the terms on https://huggingface.co/{'datasets/' if kind == 'dataset' else ''}{repo} "
                      "and log in (`huggingface-cli login` or HF_TOKEN).")
            failed.append(repo)
    if failed:
        sys.exit(f"\nNot downloaded: {', '.join(failed)}")
    print("\nAll files are in the Hugging Face cache; GPU nodes without internet can set HF_HUB_OFFLINE=1.")


if __name__ == "__main__":
    main()
