#!/usr/bin/env python
"""Judge edited images with Qwen2.5-VL (the paper's local judge).

    python evaluation/qwen_judge.py --benchmark sprite --run runs/sprite --model 7b
    python evaluation/qwen_judge.py --benchmark sprite --run runs/sprite --model 32b    # ~70 GB: 2 GPUs or one large
    python evaluation/qwen_judge.py --benchmark pie --data PIE-Bench_v1 --run runs/pie --model 7b

The judge answers yes/no questions; each answer is the probability of "Yes" against "No" from the logits of the first
answer token (no text is generated), stored with 4 decimals:
    p_check          the edit's check question on the output alone (mean over the questions; SPRITE and PIE-Bench
                     have one per edit)
    p_check_source   the same question on the source image
    p_edit           source + output: "has the requested edit been clearly carried out?"   (SPRITE)
    p_identity       source + output: is the subject the same individual (pose ignored)?    (SPRITE)
    p_artifact       source + output: does the output contain visible artifacts?            (SPRITE)
SPRITE uses both Qwen2.5-VL-7B and -32B (evaluation/summarize.py combines them); PIE-Bench uses the 7B model.

Results: <run>/qwen_<model>.csv, one row per (edit, seed); with --num-shards n each shard writes
qwen_<model>.shard<i>-of-<n>.csv (also when --out is given), and summarize.py reads them together. The outputs are
read from <run>/<edit id>/seed<k>.png (--seeds: other seeds than the protocol seed). Rows already in the result files
are kept and not judged again, so a stopped run resumes and a run on a subset adds to the file. The models are pinned
to the revisions the paper used. Attention: SDPA in the language model and eager attention in the vision encoder
(--attn mixed, the default; SDPA in the vision encoder gives wrong features with torch 2.8 on ROCm).
"""
import argparse
import os
import re
import sys

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
from evaluation.benchmarks import add_selection_args, check_selection, output_path, seeds_of  # noqa: E402
from evaluation.results import family, read_csv, shard_path, write_csv  # noqa: E402

MODELS = {"7b": "Qwen/Qwen2.5-VL-7B-Instruct", "32b": "Qwen/Qwen2.5-VL-32B-Instruct"}
REVISIONS = {"Qwen/Qwen2.5-VL-7B-Instruct": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
             "Qwen/Qwen2.5-VL-32B-Instruct": "7cfb30d71a1f4f49a57592323337a4a4727301da"}
MIN_PIXELS, MAX_PIXELS = 256 * 28 * 28, 768 * 768   # per image: limits the number of vision tokens

PAIR_QUESTIONS = {
    "p_edit": ("The first image is the original photo and the second image is an edited version of it. "
               "The requested edit was: \"{instruction}\" "
               "Has this edit been clearly carried out in the second image? Answer Yes or No."),
    "p_identity": ("The first image is the original photo and the second image is an edited version of it. "
                   "Ignoring any change in pose, position or facing direction, is {subject_the} in the second image "
                   "the same individual as in the first image, with the same breed or species, the same colors and "
                   "the same markings? Answer Yes or No."),
    "p_artifact": ("The first image is the original photo and the second image is an edited version of it. "
                   "Look at the second image. Does it contain visible artifacts, such as blurry or smeared patches, "
                   "visible seams or rectangular regions, duplicated or missing body parts, distorted anatomy, or "
                   "unnatural textures? Answer Yes or No."),
}
COLUMNS = {"sprite": ["p_check", "p_check_source", "p_edit", "p_identity", "p_artifact"],
           "pie": ["p_check", "p_check_source"]}


def the_subject(subject):
    """'a brown dog' -> 'the brown dog' (the main subject if there is no phrase)."""
    s = (subject or "the main subject").strip()
    return re.sub(r"^(a|an)\s+", "the ", s, flags=re.I)


class QwenJudge:
    def __init__(self, model_id, device="cuda:0", attn="mixed", min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
                 revision=None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        impl = {"mixed": {"text_config": "sdpa", "vision_config": "eager"}, "eager": "eager", "sdpa": "sdpa"}[attn]
        revision = revision or REVISIONS.get(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, attn_implementation=impl, device_map=device).eval()
        self.proc = AutoProcessor.from_pretrained(model_id, revision=revision, min_pixels=min_pixels,
                                                  max_pixels=max_pixels)
        tok = self.proc.tokenizer
        self.yes_id = tok.encode("Yes", add_special_tokens=False)[0]
        self.no_id = tok.encode("No", add_special_tokens=False)[0]
        assert self.yes_id != self.no_id

    def _image(self, path):
        return {"type": "image", "image": f"file://{os.path.abspath(path)}",
                "min_pixels": self.min_pixels, "max_pixels": self.max_pixels}

    def _p_yes(self, content):
        from qwen_vl_utils import process_vision_info
        messages = [{"role": "user", "content": content}]
        text = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.proc(text=[text], images=images, videos=videos, padding=True,
                           return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        two = self.torch.stack([logits[self.yes_id], logits[self.no_id]])
        return float(self.torch.softmax(two, 0)[0])

    def p_yes_single(self, image, question):
        """P(yes) for a question about one image."""
        q = question if "Answer Yes or No" in question else question + " Answer Yes or No."
        return self._p_yes([self._image(image), {"type": "text", "text": q}])

    def p_yes_pair(self, source, edited, question):
        """P(yes) for a question about a source image and its edited version."""
        return self._p_yes([{"type": "text", "text": "First image (original):"}, self._image(source),
                            {"type": "text", "text": "Second image (edited):"}, self._image(edited),
                            {"type": "text", "text": question}])


def judge_edit(judge, edit, output, columns):
    """-> {column: "0.xxxx"} for one edit."""
    fmt = lambda p: f"{p:.4f}"   # noqa: E731
    r = {}
    if "p_check" in columns:
        r["p_check"] = fmt(sum(judge.p_yes_single(output, q) for q in edit["check"]) / len(edit["check"]))
        r["p_check_source"] = fmt(sum(judge.p_yes_single(edit["image"], q) for q in edit["check"]) / len(edit["check"]))
    instruction = edit["instruction"] or f"change the image from '{edit['source_prompt']}' to '{edit['target_prompt']}'"
    fill = dict(instruction=instruction, subject_the=the_subject(edit["subject"]))
    for col, q in PAIR_QUESTIONS.items():
        if col in columns:
            r[col] = fmt(judge.p_yes_pair(edit["image"], output, q.format(**fill)))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_args(ap)
    ap.add_argument("--run", required=True, help="folder of the outputs (<run>/<edit id>/seed<k>.png)")
    ap.add_argument("--model", default="7b", help="7b, 32b, or a Hugging Face model id of Qwen2.5-VL")
    ap.add_argument("--revision", default=None, help="model revision (default: the paper's for 7b and 32b)")
    ap.add_argument("--out", default=None, help="result CSV (default: <run>/qwen_<model>.csv; a shard suffix is "
                    "added with --num-shards > 1)")
    ap.add_argument("--device", default=None, help='device map: "cuda:0" (default for 7B) or "auto" (several GPUs; '
                    "default for 32B)")
    ap.add_argument("--attn", default="mixed", choices=["mixed", "eager", "sdpa"],
                    help="mixed = eager attention in the vision encoder, SDPA in the language model")
    args = ap.parse_args(argv)
    edits = check_selection(ap, args)
    model_id = MODELS.get(args.model.lower(), args.model)
    short = {v: k for k, v in MODELS.items()}.get(model_id)   # file name qwen_7b / qwen_32b (read by summarize.py)
    base = args.out or os.path.join(args.run, "qwen_" + (short or re.sub(r"[^A-Za-z0-9._-]+", "-", model_id)) + ".csv")
    out = shard_path(base, args.shard, args.num_shards)
    jobs = [(e, s) for e in edits for s in seeds_of(e, args.seeds)]
    missing = [f"{e['id']} seed {s}" for e, s in jobs if not os.path.isfile(output_path(args.run, e, s))]
    if missing:
        ap.error(f"{len(missing)} of {len(jobs)} outputs missing in {args.run}, e.g. {missing[:3]}")
    columns = COLUMNS[args.benchmark]

    done = set(read_csv(base))                    # rows in the result file and in all its shard files
    rows = read_csv(out, all_shards=False)        # rows of the file this process writes (kept)
    todo = [(e, s) for e, s in jobs if (e["id"], s) not in done]
    print(f"{args.benchmark}: {len(jobs)} outputs selected, {len(todo)} to judge with {model_id} -> {out}"
          + (f" (rows also read from {len(family(base))} files)" if len(family(base)) > 1 else ""), flush=True)
    if not todo:
        return
    judge = QwenJudge(model_id, args.device or ("auto" if "32B" in model_id else "cuda:0"), args.attn,
                      revision=args.revision)
    for i, (e, seed) in enumerate(todo):
        r = dict(id=e["id"], seed=seed, model=model_id, **judge_edit(judge, e, output_path(args.run, e, seed), columns))
        rows[(e["id"], seed)] = r
        write_csv(out, rows, ["id", "seed", "model"] + columns)   # after every edit: a killed run keeps its rows
        print(f"[{i + 1}/{len(todo)}] {e['id']} seed {seed}: " + " ".join(f"{c}={r[c]}" for c in columns), flush=True)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
