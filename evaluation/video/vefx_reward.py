#!/usr/bin/env python
"""Instruction following (IF, 1-4) of a run with VEFX-Reward-32B, through the official VEFX-Bench inference code.

    git clone https://github.com/Visko-Platform/VEFX-Bench && git -C VEFX-Bench checkout a824377
    python evaluation/video/vefx_reward.py --benchmark ivebench --run runs/ivebench --vefx-repo VEFX-Bench \
        --out results/ivebench_vefx.csv

Input per edit: the source clip and the output as MP4 files (the source is written once with the same H.264 settings as
the outputs, into --work), and the benchmark's instruction. The official code samples 4 frames per second (decord, at
most 399,360 pixels per frame) and turns the ordinal reward head into expected scores IF (instruction following),
RQ (render quality) and EE (edit exclusivity), each 1-4; the paper reports IF.
Two placement changes, no change of the computation: the 32B model (about 66 GB in bf16) is spread over all visible GPUs
(device_map="auto") with the reward head on the input's GPU, and the vision tower uses eager attention (on ROCm,
scaled_dot_product_attention is wrong for its non-contiguous key/value tensors; the text part keeps SDPA).
Pass --with-source to also score the source clip as an output (IF near 1 without an edit). The VEFX-Bench files are
checked against the pinned commit (pins.py; --allow-other-code runs other versions) and the model loads at its pinned
Hugging Face revision.
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, REPO)
from evaluation.video import benchmarks as B  # noqa: E402
from evaluation.video import pins  # noqa: E402
from evaluation.video.action_success import gpu_budget  # noqa: E402
from evaluation.video.background import write_csv, write_mp4  # noqa: E402

MODEL = "32B"


def load_reward(vefx_repo, model=MODEL, max_memory="58GiB"):
    """The official VEFXReward with the model placed over all visible GPUs (see the module docstring)."""
    import torch
    sys.path.insert(0, os.path.abspath(vefx_repo))
    from vefx_reward import inference as VI
    from vefx_reward.model import Qwen3VLRewardModelBT

    class VEFX(VI.VEFXReward):
        """VEFXReward.__init__ of the official code, except for device_map and attn_implementation."""

        def __init__(self, model_path, dtype=torch.bfloat16, fps=VI.DEFAULT_FPS,
                     max_frame_pixels=VI.DEFAULT_MAX_FRAME_PIXELS):
            from huggingface_hub import hf_hub_download
            from transformers import AutoProcessor
            model_path = VI.MODEL_REGISTRY.get(model_path, model_path)
            self.dtype, self.fps, self.max_frame_pixels = dtype, fps, max_frame_pixels
            try:
                with open(hf_hub_download(model_path, "vefx_config.json", revision=pins.revision(model_path)),
                          encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception:                                   # noqa: BLE001  (as the official code)
                cfg = {}
            self.num_classes = cfg.get("num_classes", VI.DEFAULT_NUM_CLASSES)
            self.output_dim = cfg.get("output_dim", VI.DEFAULT_OUTPUT_DIM)
            self.use_ordinal = cfg.get("use_ordinal", True)
            reward_token = cfg.get("reward_token", "special")
            self.processor = AutoProcessor.from_pretrained(model_path, padding_side="right",
                                                           revision=pins.revision(model_path))
            existing = set(self.processor.tokenizer.get_vocab().keys())
            add = [t for t in VI.SPECIAL_TOKENS if t not in existing]
            if add:
                self.processor.tokenizer.add_special_tokens({"additional_special_tokens": add})
            special_token_ids = self.processor.tokenizer.convert_tokens_to_ids(VI.SPECIAL_TOKENS)
            n = torch.cuda.device_count()
            place = (dict(device_map="auto", max_memory={i: gpu_budget(i, max_memory) for i in range(n)}) if n > 1
                     else dict(device_map="cuda:0"))
            rev = pins.revision(model_path)
            self.model = Qwen3VLRewardModelBT.from_pretrained(
                model_path, dtype=dtype, output_dim=self.output_dim, reward_token=reward_token,
                special_token_ids=special_token_ids, use_ordinal=self.use_ordinal, num_classes=self.num_classes,
                use_cache=True, attn_implementation={"text_config": "sdpa", "vision_config": "eager"}, revision=rev,
                **place)
            self.model.resize_token_embeddings(len(self.processor.tokenizer))
            self.model.eval()
            self.device = self.model.get_input_embeddings().weight.device
            if n > 1:
                # the official forward indexes the logits with a mask built from input_ids (first GPU): keep the
                # reward head there; accelerate's hook moves the hidden states to it
                from accelerate.hooks import AlignDevicesHook, add_hook_to_module, remove_hook_from_module
                remove_hook_from_module(self.model.rm_head)
                self.model.rm_head.to(self.device)
                add_hook_to_module(self.model.rm_head, AlignDevicesHook(execution_device=self.device,
                                                                        io_same_device=False))

    return VEFX(model)


def source_mp4(edit, data, work):
    """The source clip as MP4 (same writer and settings as the outputs), cached in <work>/sources/."""
    import tempfile
    p = os.path.join(work, "sources", edit["benchmark"], edit["clip"] + ".mp4")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(p))
        os.close(fd)
        write_mp4(tmp, B.source_frames(edit, data), fps=16)
        os.replace(tmp, p)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    B.add_selection_args(ap)
    ap.add_argument("--run", required=True, help="run folder (<run>/<id>/seed<k>.mp4)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the benchmark's protocol seeds")
    ap.add_argument("--out", required=True, help="per-edit CSV to write")
    ap.add_argument("--vefx-repo", "--vefx_repo", dest="vefx_repo", required=True,
                    help="clone of github.com/Visko-Platform/VEFX-Bench (commit a824377)")
    ap.add_argument("--work", default=None, help="folder for the source MP4s (default: <out without .csv>_work)")
    ap.add_argument("--with-source", "--with_source", dest="with_source", action="store_true")
    ap.add_argument("--allow-other-code", "--allow_other_code", dest="allow_other_code", action="store_true",
                    help="run even if the VEFX-Bench files differ from the pinned commit")
    ap.add_argument("--model", default=MODEL, help="32B (default), 4B or a Hugging Face id")
    a = ap.parse_args(argv)
    if not os.path.isdir(os.path.join(a.vefx_repo, "vefx_reward")):
        ap.error(f"{a.vefx_repo} is not a VEFX-Bench clone (no vefx_reward/)")
    pins.check_files(a.vefx_repo, pins.VEFX_CODE_SHA256, f"VEFX-Bench code (commit {pins.VEFX_COMMIT})",
                     a.allow_other_code)
    edits = B.check_selection(ap, a)
    todo = [(e, s) for e in edits for s in (a.seeds if a.seeds is not None else e["seeds"])]
    missing = [f"{e['id']}/seed{s}" for e, s in todo if not os.path.exists(B.output_path(a.run, e, s))]
    if missing:
        ap.error(f"{len(missing)} outputs missing in {a.run}, e.g. {missing[:3]}")
    work = a.work or os.path.splitext(os.path.abspath(a.out))[0] + "_work"
    t0 = time.time()
    R = load_reward(a.vefx_repo, a.model)
    print(f"VEFX-Reward {a.model} loaded in {time.time() - t0:.0f} s", flush=True)
    rows, done_src = [], set()
    for e, s in todo:
        src = source_mp4(e, a.data, work)
        jobs = [(s, B.output_path(a.run, e, s))]
        if a.with_source and e["id"] not in done_src:
            done_src.add(e["id"])
            jobs.insert(0, ("source", src))
        for k, p in jobs:
            t1 = time.time()
            sc = R.score(src, p, e["instruction"])
            r = dict(benchmark=e["benchmark"], id=e["id"], category=e["category"], seed=k,
                     **{f"vefx_{d}": v for d, v in sc.items()}, seconds=round(time.time() - t1, 1))
            rows.append(r)
            print(r, flush=True)
    write_csv(a.out, rows)
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
