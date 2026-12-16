#!/usr/bin/env python
"""Edit success judged by GPT-5.5 (OpenAI API) or Opus 5 (Anthropic API), from 8 frames of the source and of the
output.

    export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY=...; OPUS_MODEL = the provider's model id of Opus 5
    python evaluation/video/api_judge.py judge --benchmark five --run runs/five --provider openai --model gpt-5.5 \
        --out results/judge
    python evaluation/video/api_judge.py judge --benchmark ivebench --run runs/ivebench --provider anthropic \
        --model "$OPUS_MODEL" --out results/judge
    python evaluation/video/api_judge.py judge ... --dry-run          # print the first request, no API call
    # the paper's stored judgments (Hugging Face dataset Oshikaka/ultraedit-api-judge, gated with manual approval;
    # results/<judge>/videos.jsonl)
    python evaluation/video/api_judge.py import --stored videos.jsonl --judge openai__gpt-5.5 --out results/judge

Protocol (as in the paper): one call per output. The judge sees 8 frames of the source clip and 8 frames of the output
at the same time points (uniform over the clip, each resized to 512 px wide, JPEG), the benchmark's instruction and its
yes/no question(s), and answers with JSON {edit_success, preserved, artifacts, reason}; the method is never named. The
source clip is shown as an H.264 MP4 written with the outputs' settings; both videos are decoded with OpenCV. Provider
defaults are used (no temperature, no reasoning settings; for Opus 5 its default adaptive thinking). A refusal or
an unparsable answer is recorded with ok = false and retried on the next run; no other model is substituted.
Answers are appended to <out>/<provider>__<model>.jsonl (one line per benchmark, id and seed, with the run folder and
the SHA-256 of the judged output file); rerunning the command skips an output only if it has a valid answer for the
same file, so a rerun output is judged again. One process per result file: --workers runs calls in parallel
(--num-shards > 1 is refused, so that two processes never append to the same file). The edit success rate of a benchmark is the mean of edit_success
over its edits (IVEBench: per edit, the mean over the three runs first): see summarize.py.
API keys come only from the environment: OPENAI_API_KEY (and OPENAI_BASE_URL for an OpenAI-compatible endpoint),
ANTHROPIC_API_KEY (or AWS credentials with --bedrock-region, for Amazon Bedrock with the Bedrock model id).
"""
import argparse
import base64
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, REPO)
from evaluation.video import benchmarks as B  # noqa: E402
from evaluation.video import pins  # noqa: E402
from evaluation.video.background import write_mp4  # noqa: E402

VIDEO_PROMPT = """You are evaluating a text-guided video edit.
The first {n} images are frames of the original video and the next {n} images are frames of the edited video, both in temporal order and taken at the same time points (uniformly over the clip). The edited video is the output of an editing method that was asked to apply this edit:

Edit: {instruction}

A successful edit makes the answer to the following question(s) "yes" for the edited video:
{checks}

Compare the edited frames with the original frames and answer with a JSON object with exactly these keys:
"edit_success": true only if the requested edit is clearly and completely visible in the edited video. For an edit of motion, action or pose, judge it over the whole sequence of frames. Answer false if the edit is missing, partial or ambiguous, or if the edited video is essentially unchanged from the original.
"preserved": true if everything that the edit does not ask to change is kept: the edited subject is still the same individual or object (same identity, colors and markings, unless the edit asks to change them) and the rest of the scene is essentially the same.
"artifacts": true if the edited video has clearly visible artifacts (distorted, extra or missing body parts, melted or smeared regions, broken textures, objects that appear, vanish or change between frames).
"reason": one short sentence."""
KEYS = ("edit_success", "preserved", "artifacts")
VIDEO_PROMPT_SHA = hashlib.sha256(VIDEO_PROMPT.encode()).hexdigest()[:12]
N_FRAMES, WIDTH = 8, 512
# benchmark names and edit ids of the stored judgments (the paper's judge pack) -> this folder's
PACK_BENCHMARK = {"five": "five", "nrv": "nrvbench", "ivebench": "ivebench"}


# ------------------------------------------------------------------ request content
def read_frames_cv2(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f[..., ::-1])
    cap.release()
    if not fr:
        raise RuntimeError(f"cannot decode {path}")
    return fr


def sample_jpegs(frames, n=N_FRAMES, width=WIDTH):
    from PIL import Image
    out = []
    for i in np.linspace(0, len(frames) - 1, n).round().astype(int):
        im = Image.fromarray(np.ascontiguousarray(frames[i]))
        if width and im.width != width:
            im = im.resize((width, round(im.height * width / im.width)), Image.BICUBIC)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=90)
        out.append(b.getvalue())
    return out


def source_mp4(edit, data, work):
    import tempfile
    p = os.path.join(work, "sources", edit["benchmark"], edit["clip"] + ".mp4")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(p))
        os.close(fd)
        write_mp4(tmp, B.source_frames(edit, data), fps=16)
        os.replace(tmp, p)
    return p


def build(edit, source_path, output_path):
    """[('text', str) | ('jpeg', bytes)] in the order the judge sees them."""
    s = sample_jpegs(read_frames_cv2(source_path))
    o = sample_jpegs(read_frames_cv2(output_path))
    checks = "\n".join(f"- {_clean(q)}" for q in edit["check"])
    return ([("text", f"Original video, {N_FRAMES} frames:")] + [("jpeg", x) for x in s]
            + [("text", f"Edited video, {N_FRAMES} frames at the same time points:")] + [("jpeg", x) for x in o]
            + [("text", VIDEO_PROMPT.format(n=N_FRAMES, instruction=_clean(edit["instruction"]), checks=checks))])


def _clean(text):
    """Benchmark text as the judge reads it: zero-width spaces removed (one FiVE-Bench question has two)."""
    return text.replace("\u200b", "")


def parse(text):
    """The JSON answer -> {edit_success, preserved, artifacts, reason}, or None."""
    if not text:
        return None
    for i in [i for i, ch in enumerate(text) if ch == "{"] or [None]:   # the first JSON object that has the keys
        try:
            d = json.JSONDecoder().raw_decode(text[i:])[0] if i is not None else json.loads(text)
        except json.JSONDecodeError:
            continue
        out = _fields(d)
        if out is not None:
            return out
    return None


def _fields(d):
    if not isinstance(d, dict):
        return None
    out = {}
    for k in KEYS:
        v = d.get(k)
        if isinstance(v, str) and v.strip().lower() in ("true", "false", "yes", "no"):
            v = v.strip().lower() in ("true", "yes")
        elif isinstance(v, int) and not isinstance(v, bool) and v in (0, 1):
            v = bool(v)
        if not isinstance(v, bool):
            return None
        out[k] = v
    out["reason"] = str(d.get("reason", ""))[:500]
    return out


# ------------------------------------------------------------------ providers
def b64(x):
    return base64.b64encode(x).decode()


class OpenAIJudge:
    """Chat Completions (OpenAI or an OpenAI-compatible endpoint), images as data URLs with detail "high"."""

    def __init__(self, model, base_url=None, timeout=300):
        import requests
        self.model, self.timeout = model, timeout
        self.base = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not self.key:
            raise SystemExit("set OPENAI_API_KEY")
        self.session = requests.Session()

    def body(self, parts):
        content = [{"type": "text", "text": x} if k == "text" else
                   {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64(x)}", "detail": "high"}}
                   for k, x in parts]
        return {"model": self.model, "messages": [{"role": "user", "content": content}],
                "response_format": {"type": "json_object"}}

    def __call__(self, parts):
        """-> (answer text or None, error or None, metadata)"""
        r = self.session.post(f"{self.base}/chat/completions", json=self.body(parts), timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self.key}"})
        if r.status_code != 200:
            return None, f"HTTP {r.status_code}: {r.text[:300]}", {"status": r.status_code}
        j = r.json()
        ch = j["choices"][0]
        text = ch["message"].get("content") or ""
        return text, None if text else f"empty answer ({ch.get('finish_reason')})", {
            "model_version": j.get("model"), "response_id": j.get("id"), "usage": j.get("usage", {})}


class AnthropicJudge:
    """Messages API (official anthropic SDK); Amazon Bedrock with bedrock_region."""

    def __init__(self, model, bedrock_region=None, max_tokens=16000):
        import anthropic
        self.anthropic, self.model, self.max_tokens = anthropic, model, max_tokens
        if bedrock_region:
            self.client = anthropic.AnthropicBedrockMantle(aws_region=bedrock_region)
        else:
            if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
                raise SystemExit("set ANTHROPIC_API_KEY (or pass --bedrock-region)")
            self.client = anthropic.Anthropic()

    def content(self, parts):
        return [{"type": "text", "text": x} if k == "text" else
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64(x)}}
                for k, x in parts]

    def __call__(self, parts):
        a = self.anthropic
        try:
            r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens,
                                            messages=[{"role": "user", "content": self.content(parts)}])
        except (a.AuthenticationError, a.PermissionDeniedError, a.NotFoundError) as e:
            raise SystemExit(f"the API rejected the key or the model id: {e}")
        except a.APIStatusError as e:
            return None, f"HTTP {e.status_code}: {str(e)[:300]}", {"status": e.status_code}
        except a.APIConnectionError as e:
            return None, f"connection error: {e}", {}
        meta = {"model_version": r.model, "response_id": r.id, "stop_reason": r.stop_reason,
                "usage": r.usage.to_dict() if hasattr(r.usage, "to_dict") else {}}
        if r.stop_reason == "refusal":
            return None, "refusal", meta
        text = "".join(b.text for b in r.content if b.type == "text")
        return text, None if text else f"empty answer ({r.stop_reason})", meta


# ------------------------------------------------------------------ results
def result_file(out, provider, model):
    return os.path.join(out, f"{provider}__{re.sub(r'[^A-Za-z0-9._-]+', '-', model)}.jsonl")


def read_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass                                # a line cut off by a killed run: that output is judged again
    return out


def answers(path):
    """{(benchmark, id, seed): answer} of the valid answers in a result file (a later answer wins)."""
    return {(d["benchmark"], d["id"], int(d["seed"])): d for d in read_jsonl(path) if d.get("ok")}


def judge_main(a, ap):
    edits = B.check_selection(ap, a)
    todo = [(e, s) for e in edits for s in (a.seeds if a.seeds is not None else e["seeds"])]
    missing = [f"{e['id']}/seed{s}" for e, s in todo if not os.path.exists(B.output_path(a.run, e, s))]
    if missing:
        ap.error(f"{len(missing)} outputs missing in {a.run}, e.g. {missing[:3]}")
    work = a.work or os.path.join(os.path.abspath(a.out), "work")
    path = result_file(a.out, a.provider, a.model)
    done = answers(path)
    sha = {(e["id"], s): pins.sha256_file(B.output_path(a.run, e, s)) for e, s in todo}
    todo = [(e, s) for e, s in todo
            if done.get((e["benchmark"], e["id"], s), {}).get("output_sha256") != sha[(e["id"], s)]]
    print(f"{len(todo)} outputs to judge -> {path}", flush=True)
    if a.dry_run:
        if todo:
            e, s = todo[0]
            for k, x in build(e, source_mp4(e, a.data, work), B.output_path(a.run, e, s)):
                print(x if k == "text" else f"<image/jpeg, {len(x) // 1024} KB>")
        return
    if not todo:
        return
    call = (OpenAIJudge(a.model, a.openai_base_url) if a.provider == "openai"
            else AnthropicJudge(a.model, a.bedrock_region))
    os.makedirs(a.out, exist_ok=True)
    lock, cnt = threading.Lock(), {"ok": 0, "fail": 0}

    def work_one(job):
        e, s = job
        res, text, err, meta = None, None, None, {}
        try:
            parts = build(e, source_mp4(e, a.data, work), B.output_path(a.run, e, s))
            for i in range(a.tries):
                text, err, meta = call(parts)
                res = parse(text) if text else None
                if res is not None:
                    err = None
                    break
                err = err or f"unparsable answer: {(text or '')[:300]!r}"
                if meta.get("status") in (400, 413) or err == "refusal":
                    break
                if i < a.tries - 1:
                    time.sleep(min(60, 2 * 2 ** i))
        except Exception as ex:                          # noqa: BLE001  (decode errors etc.: record and go on)
            err = f"{type(ex).__name__}: {ex}"
        d = dict(benchmark=e["benchmark"], id=e["id"], seed=s, category=e["category"], ok=res is not None,
                 **(res or {}), raw=text, err=err, run=os.path.abspath(a.run), output_sha256=sha[(e["id"], s)],
                 provider=a.provider, model=a.model, video_prompt_sha=VIDEO_PROMPT_SHA,
                 n_frames=N_FRAMES, frame_width=WIDTH, time=time.strftime("%Y-%m-%d %H:%M:%S"), **meta)
        with lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(d) + "\n")
            cnt["ok" if res else "fail"] += 1
            if err:
                print(f"{e['id']} seed {s}: {err[:200]}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work_one, todo))
    print(f"ok {cnt['ok']}, failed {cnt['fail']}" + (" (run the same command again to retry)" if cnt["fail"] else ""))


def import_main(a):
    """Convert the paper's stored judgments (judge-pack format: benchmark five / nrv / ivebench, edit_id, method,
    seed) into this folder's result format, keeping UltraEdit's answers ('ultraedit')."""
    rows = []
    for d in read_jsonl(a.stored):
        if d.get("method") != "ultraedit" or not d.get("ok"):
            continue
        b, eid = PACK_BENCHMARK[d["benchmark"]], d["edit_id"]
        if b == "five":                       # <video>[_s<k>]__<type> -> <video>__<type>
            clip, typ = eid.split("__")
            eid = f"{re.sub(r'_s[0-9]+$', '', clip)}__{typ}"
        elif b == "ivebench":                 # iveb_<n> -> short_<n> (IVEBench's video name)
            eid = "short_" + eid.split("_")[1]
        rows.append(dict(benchmark=b, id=eid, seed=int(d["seed"]), category=d.get("category"), ok=True,
                         **{k: d[k] for k in KEYS}, reason=d.get("reason", ""), provider=d.get("provider"),
                         model=d.get("model"), stored_prompt_sha=d.get("prompt_sha"), stored=True))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"{a.judge}.jsonl")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; choose another --judge name or folder (answers are never overwritten)")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} answers -> {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge", help="judge the outputs of a run (calls the API)")
    B.add_selection_args(j)
    j.add_argument("--run", required=True, help="run folder (<run>/<id>/seed<k>.mp4)")
    j.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the benchmark's protocol seeds")
    j.add_argument("--provider", required=True, choices=["openai", "anthropic"])
    j.add_argument("--model", required=True, help="exact model id (the paper: GPT-5.5 and Opus 5)")
    j.add_argument("--out", required=True, help="folder of the result files")
    j.add_argument("--work", default=None, help="folder for the source MP4s (default: <out>/work)")
    j.add_argument("--openai-base-url", "--openai_base_url", "--openai-base", dest="openai_base_url", default=None,
                   help="OpenAI-compatible endpoint (default: $OPENAI_BASE_URL, else https://api.openai.com/v1)")
    j.add_argument("--bedrock-region", "--bedrock_region", dest="bedrock_region", default=None,
                   help="--provider anthropic on Amazon Bedrock (AWS credentials; --model takes the Bedrock model id)")
    j.add_argument("--workers", type=int, default=8)
    j.add_argument("--tries", type=int, default=6)
    j.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    i = sub.add_parser("import", help="convert stored judgments of the paper's judge pack")
    i.add_argument("--stored", required=True, help="results/<judge>/videos.jsonl of the judge pack")
    i.add_argument("--judge", required=True, help="name of the result file, e.g. openai__gpt-5.5")
    i.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "judge":
        if a.num_shards != 1:
            j.error("the judge appends to one result file per model: run one process and raise --workers instead "
                    "of --num-shards")
        judge_main(a, j)
    else:
        if not os.path.exists(a.stored):
            i.error(f"{a.stored} not found")
        import_main(a)


if __name__ == "__main__":
    main()
