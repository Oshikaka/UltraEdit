#!/usr/bin/env python
"""Action success (AS) of a run on the IVEBench motion subset: a whole-video judge, Qwen3-VL-32B-Instruct.

    python evaluation/video/action_success.py --benchmark ivebench --run runs/ivebench --out results/ivebench_as.csv

The judge sees all 41 frames (16 fps, each resized to 256 x 448) and answers two questions; only the logits of the
first answer token are read (no sampling, deterministic):
  Q1  the edit's yes/no question about the target motion ("Does the bird hop forward ... in this video?"),
      p_yes = softmax(logit[Yes], logit[No])[Yes];
  Q2  "Which description matches the video better?" with the source and the target motion phrases as options A and B
      (a fixed order per edit, data/ivebench_motion.yaml: mc.target_letter), p_mc = P(the target's letter);
      the reversed order is asked too (p_mc_swap; p_mc_avg = their mean, a position-bias check).
AS = 1 if p_yes > 0.5 and p_mc > 0.5. The three questions share the video prefix (its key/value cache is computed once).
The model takes about 66 GB in bf16: with several visible GPUs it is spread over them (device_map="auto").
On ROCm the vision tower uses eager attention (scaled_dot_product_attention there is wrong for its non-contiguous
key/value tensors); the text part uses SDPA. Pass --with-source to also judge the source clips (false positives).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, REPO)
from evaluation.video import benchmarks as B  # noqa: E402
from evaluation.video import pins  # noqa: E402
from evaluation.video.background import read_video, write_csv  # noqa: E402

MODEL = "Qwen/Qwen3-VL-32B-Instruct"
YES_Q = "{q} Answer Yes or No."
MC_STEM = "Which description matches the video better?"
MC_Q = "{stem}\nA. {a}\nB. {b}\nAnswer with the letter A or B only."


def gpu_budget(i, cap="58GiB"):
    """max_memory of GPU i for device_map="auto": 58 GiB (the setting of the paper's runs on 64 GB GPUs), or 90 % of a
    smaller GPU."""
    import torch
    total = torch.cuda.get_device_properties(i).total_memory / 2 ** 30
    c = float(cap.rstrip("GiB"))
    return cap if total * 0.9 >= c else f"{int(total * 0.9)}GiB"


class VideoJudge:
    def __init__(self, model_id=MODEL, max_memory="58GiB", height=256, width=448):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.h, self.w = height, width // 32 * 32
        n = torch.cuda.device_count()
        place = (dict(device_map="auto", max_memory={i: gpu_budget(i, max_memory) for i in range(n)}) if n > 1
                 else dict(device_map="cuda:0"))
        rev = pins.revision(model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, revision=rev, dtype=torch.bfloat16,
            attn_implementation={"text_config": "sdpa", "vision_config": "eager"}, **place).eval()
        self.proc = AutoProcessor.from_pretrained(model_id, revision=rev)
        self.dev = self.model.get_input_embeddings().weight.device
        tok = self.proc.tokenizer
        self.tid = {w: tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No", "A", "B")}
        assert len(set(self.tid.values())) == 4, self.tid

    def encode(self, frames, text):
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        v = {"type": "video", "video": [Image.fromarray(f) for f in frames], "sample_fps": 16.0, "raw_fps": 16.0,
             "resized_height": self.h, "resized_width": self.w}
        msgs = [{"role": "user", "content": [v, {"type": "text", "text": text}]}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos, vk = process_vision_info(msgs, image_patch_size=16, return_video_kwargs=True,
                                                 return_video_metadata=True)
        videos, metas = zip(*videos)
        enc = self.proc(text=[prompt], images=images, videos=list(videos), video_metadata=list(metas),
                        return_tensors="pt", do_resize=False, **vk)
        return enc.to(self.dev)

    def first_token_probs(self, frames, questions):
        """questions: [(text, positive token, negative token)] -> P(positive) per question."""
        torch = self.torch
        with torch.no_grad():
            encs = [self.encode(frames, q) for q, _, _ in questions]
            ids = [e["input_ids"][0] for e in encs]
            L = min(len(x) for x in ids)
            P = 0
            while P < L and all(int(x[P]) == int(ids[0][P]) for x in ids):
                P += 1
            last_vid = int((ids[0] == self.model.config.video_token_id).nonzero().max())
            P = min(P, L - 1)
            assert P > last_vid, "the video tokens must lie in the shared prefix"
            e0 = encs[0]
            pre = self.model(input_ids=e0["input_ids"][:, :P], attention_mask=e0["attention_mask"][:, :P],
                             pixel_values_videos=e0["pixel_values_videos"], video_grid_thw=e0["video_grid_thw"],
                             use_cache=True, logits_to_keep=1)
            cache = pre.past_key_values
            out = []
            for (q, pos, neg), e in zip(questions, encs):
                cache.crop(P)
                T = e["input_ids"].shape[1]
                o = self.model(input_ids=e["input_ids"][:, P:],
                               attention_mask=torch.ones(1, T, dtype=torch.long, device=self.dev),
                               past_key_values=cache, cache_position=torch.arange(P, T, device=self.dev),
                               use_cache=True, logits_to_keep=1)
                lg = o.logits[0, -1].float()
                out.append(float(torch.softmax(torch.stack([lg[self.tid[pos]], lg[self.tid[neg]]]), 0)[0]))
            del cache, pre
        return out


def questions(edit):
    """(yes/no question, MC question, reversed MC question, target letter)."""
    mc = edit["mc"]
    tl = mc["target_letter"]
    a, b = (mc["source"], mc["target"]) if tl == "B" else (mc["target"], mc["source"])
    return (edit["check"][0].strip(), MC_Q.format(stem=MC_STEM, a=a, b=b), MC_Q.format(stem=MC_STEM, a=b, b=a), tl)


def score(judge, frames, edit):
    q1, mc, mc_swap, tl = questions(edit)
    other = "A" if tl == "B" else "B"
    p_yes, p_mc, p_swap = judge.first_token_probs(
        frames, [(YES_Q.format(q=q1), "Yes", "No"), (mc, tl, other), (mc_swap, other, tl)])
    p_avg = (p_mc + p_swap) / 2
    return dict(p_yes=round(p_yes, 4), p_mc=round(p_mc, 4), p_mc_swap=round(p_swap, 4), p_mc_avg=round(p_avg, 4),
                action_success=int(p_yes > 0.5 and p_mc > 0.5), action_success_avg=int(p_yes > 0.5 and p_avg > 0.5))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    B.add_selection_args(ap)
    ap.add_argument("--run", required=True, help="run folder (<run>/<id>/seed<k>.mp4)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the benchmark's protocol seeds")
    ap.add_argument("--out", required=True, help="per-edit CSV to write")
    ap.add_argument("--with-source", "--with_source", dest="with_source", action="store_true",
                    help="also judge the source clips (rows with seed = source)")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args(argv)
    edits = B.check_selection(ap, a)
    if any("mc" not in e for e in edits):
        ap.error("action success needs the motion phrases (mc) of each edit: only --benchmark ivebench has them")
    todo = [(e, s) for e in edits for s in (a.seeds if a.seeds is not None else e["seeds"])]
    missing = [f"{e['id']}/seed{s}" for e, s in todo if not os.path.exists(B.output_path(a.run, e, s))]
    if missing:
        ap.error(f"{len(missing)} outputs missing in {a.run}, e.g. {missing[:3]}")
    t0 = time.time()
    judge = VideoJudge(a.model)
    print(f"{a.model} loaded in {time.time() - t0:.0f} s", flush=True)
    rows, done_src = [], set()
    for e, s in todo:
        src = B.source_frames(e, a.data)
        jobs = [(s, read_video(B.output_path(a.run, e, s), len(src)))]
        if a.with_source and e["id"] not in done_src:
            done_src.add(e["id"])
            jobs.insert(0, ("source", src))
        for k, v in jobs:
            t1 = time.time()
            r = dict(benchmark=e["benchmark"], id=e["id"], category=e["category"], seed=k, **score(judge, v, e),
                     n_frames=len(v), seconds=round(time.time() - t1, 1))
            rows.append(r)
            print(r, flush=True)
    write_csv(a.out, rows)
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
