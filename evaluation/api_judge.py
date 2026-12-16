#!/usr/bin/env python
"""Judge edited images with an API model (the paper's GPT-5.5 and Opus 5 columns).

    export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY=...; OPUS_MODEL = the provider's model id of Opus 5
    python evaluation/api_judge.py --benchmark sprite --run runs/sprite --provider openai --model gpt-5.5
    python evaluation/api_judge.py --benchmark sprite --run runs/sprite --provider anthropic --model "$OPUS_MODEL"
    python evaluation/api_judge.py --benchmark pie --data PIE-Bench_v1 --run runs/pie --provider anthropic \
        --model "$OPUS_MODEL"
    python evaluation/api_judge.py ... --dry-run      # print the first request, no API call

One call per output, at the provider's default settings. The judge sees the source image and the output (both PNG;
the output is resized to the source size if needed), the edit instruction and the check question(s), and answers with
a JSON object {edit_success, preserved, artifacts, reason}. The paper's GPT and Opus columns are the rate of
edit_success.

These calls cost money. The number of calls is printed before a run, and --limit N makes only N. A paid answer that
cannot be parsed is asked again at most --parse-retries times, a refusal at most --refusal-retries times (each retry
is printed); rate limits, server errors and network errors are retried up to --tries attempts; a rejected key or model
id stops the run.

Answers are appended to <run>/api_<provider>__<model>.jsonl, one line per call (with --num-shards n: one file per
shard, .shard<i>-of-<n>.jsonl, read together by summarize.py). Outputs that already have a valid answer in any of
these files are skipped, so a run can be stopped and resumed, and failed calls are made again by running it again.
--openai-base-url (or OPENAI_BASE_URL) selects an OpenAI-compatible endpoint.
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

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
from evaluation.benchmarks import add_selection_args, check_selection, output_path, seeds_of  # noqa: E402
from evaluation.results import read_jsonl, shard_path  # noqa: E402

IMAGE_PROMPT = """You are evaluating a text-guided image edit.
Image 1 is the original image. Image 2 is the output of an editing method that was asked to apply this edit:

Edit: {instruction}

A successful edit makes the answer to the following question(s) "yes" for Image 2:
{checks}

Compare Image 2 with Image 1 and answer with a JSON object with exactly these keys:
"edit_success": true only if the requested edit is clearly and completely visible in Image 2. Answer false if the edit is missing, partial or ambiguous, or if Image 2 is essentially unchanged from Image 1.
"preserved": true if everything that the edit does not ask to change is kept: the edited subject is still the same individual or object (same identity, colors and markings, unless the edit asks to change them) and the rest of the scene is essentially the same.
"artifacts": true if Image 2 has clearly visible artifacts (distorted, extra or missing body parts, melted or smeared regions, broken textures).
"reason": one short sentence."""

KEYS = ("edit_success", "preserved", "artifacts")
PROMPT_SHA = hashlib.sha256(IMAGE_PROMPT.encode()).hexdigest()[:12]
KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
STOP = (401, 404)               # wrong key or model id: stop the whole run
NO_RETRY = (400, 403, 413)      # bad request / refused / too large: retrying will not help


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


class Refusal(Exception):
    """The model declined to answer (a paid call)."""


def png_bytes(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def build_parts(edit, output):
    """-> [("text", str) | ("image", png bytes)] in the order the judge sees them."""
    from PIL import Image
    src = Image.open(edit["image"]).convert("RGB")
    out = Image.open(output).convert("RGB")
    if out.size != src.size:
        out = out.resize(src.size, Image.BICUBIC)
    checks = "\n".join(f"- {q}" for q in edit["check"])
    return [("text", "Image 1 (original):"), ("image", png_bytes(src)), ("text", "Image 2 (edited):"),
            ("image", png_bytes(out)), ("text", IMAGE_PROMPT.format(instruction=edit["instruction"], checks=checks))]


def b64(x):
    return base64.b64encode(x).decode()


def call_openai(args, parts):
    """Chat Completions with a JSON-object response. -> (text, usage, meta)."""
    import requests
    content = [{"type": "text", "text": x} if kind == "text" else
               {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64(x)}", "detail": "high"}}
               for kind, x in parts]
    body = {"model": args.model, "messages": [{"role": "user", "content": content}],
            "response_format": {"type": "json_object"}}
    r = requests.post(f"{args.openai_base_url}/chat/completions", json=body, timeout=args.timeout,
                      headers={"Authorization": f"Bearer {os.environ[KEY_ENV['openai']].strip()}"})
    if r.status_code != 200:
        raise ApiError(r.status_code, r.text[:500])
    j = r.json()
    ch = j["choices"][0]
    if ch["message"].get("refusal"):
        raise Refusal(str(ch["message"]["refusal"])[:300])
    meta = {"model_version": j.get("model"), "response_id": j.get("id"), "finish_reason": ch.get("finish_reason")}
    return ch["message"].get("content") or "", j.get("usage", {}), meta


_ANTHROPIC = {}


def call_anthropic(args, parts):
    """Messages API (official SDK; the model's default thinking and effort). -> (text, usage, meta)."""
    import anthropic
    if "client" not in _ANTHROPIC:
        _ANTHROPIC["client"] = anthropic.Anthropic(timeout=args.timeout, max_retries=0)   # retries: see work()
    content = [{"type": "text", "text": x} if kind == "text" else
               {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(x)}}
               for kind, x in parts]
    try:
        msg = _ANTHROPIC["client"].messages.create(model=args.model, max_tokens=16000,
                                                   messages=[{"role": "user", "content": content}])
    except anthropic.APIStatusError as e:
        raise ApiError(e.status_code, str(e)[:500]) from e
    if msg.stop_reason == "refusal":
        details = getattr(msg, "stop_details", None)
        raise Refusal(f"stop_reason refusal, category {getattr(details, 'category', None)}")
    text = "".join(b.text for b in msg.content if b.type == "text")
    meta = {"model_version": msg.model, "response_id": msg.id, "finish_reason": msg.stop_reason}
    return text, msg.usage.to_dict(), meta


def _answer(d):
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


def parse(text):
    """The first JSON object in the answer that has the three keys -> {edit_success, preserved, artifacts, reason},
    or None."""
    if not text:
        return None
    for m in re.finditer(r"\{", text):
        try:
            res = _answer(json.JSONDecoder().raw_decode(text[m.start():])[0])
        except json.JSONDecodeError:
            continue
        if res is not None:
            return res
    return None


def answered(path):
    """{(id, seed)} with a valid answer in a results file or its shard files."""
    return {(d["id"], int(d["seed"])) for d in read_jsonl(path) if d.get("ok")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_args(ap)
    ap.add_argument("--run", required=True, help="folder of the outputs (<run>/<edit id>/seed<k>.png)")
    ap.add_argument("--provider", required=True, choices=list(KEY_ENV))
    ap.add_argument("--model", required=True, help="exact API model id (paper: GPT-5.5 and Opus 5)")
    ap.add_argument("--out", default=None, help="results file (default: <run>/api_<provider>__<model>.jsonl; a shard "
                    "suffix is added with --num-shards > 1)")
    ap.add_argument("--limit", type=int, default=0, help="make at most N calls (outputs without an answer, in order)")
    ap.add_argument("--workers", type=int, default=8, help="parallel calls")
    ap.add_argument("--tries", type=int, default=6, help="attempts per output on rate limits, server and network "
                    "errors")
    ap.add_argument("--parse-retries", "--parse_retries", dest="parse_retries", type=int, default=2,
                    help="paid retries of an answer that cannot be parsed")
    ap.add_argument("--refusal-retries", "--refusal_retries", dest="refusal_retries", type=int, default=1,
                    help="paid retries of a refusal")
    ap.add_argument("--timeout", type=float, default=300, help="seconds per call")
    ap.add_argument("--openai-base-url", "--openai-base", "--openai_base_url", dest="openai_base_url",
                    default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true",
                    help="print the first request and exit (no API call)")
    args = ap.parse_args(argv)
    edits = check_selection(ap, args)
    jobs = [(e, s) for e in edits for s in seeds_of(e, args.seeds)]
    if not jobs:
        ap.error("no edits selected")
    missing = [f"{e['id']} seed {s}" for e, s in jobs if not os.path.isfile(output_path(args.run, e, s))]
    if missing:
        ap.error(f"{len(missing)} of {len(jobs)} outputs missing in {args.run}, e.g. {missing[:3]}")
    tag = f"{args.provider}__{re.sub(r'[^A-Za-z0-9._-]+', '-', args.model)}"
    base = args.out or os.path.join(args.run, f"api_{tag}.jsonl")
    out = shard_path(base, args.shard, args.num_shards)
    if args.dry_run:
        e, s = jobs[0]
        for kind, x in build_parts(e, output_path(args.run, e, s)):
            print(x if kind == "text" else f"<image/png, {len(x) // 1024} KB>")
        return
    if not os.environ.get(KEY_ENV[args.provider], "").strip():
        ap.error(f"set {KEY_ENV[args.provider]}")

    done = answered(base)
    todo = [(e, s) for e, s in jobs if (e["id"], s) not in done]
    if args.limit:
        todo = todo[:args.limit]
    n_done = sum((e["id"], s) in done for e, s in jobs)
    print(f"{args.benchmark}: {len(jobs)} outputs, {n_done} answered, {len(todo)} calls to make "
          f"({args.provider} {args.model}) -> {out}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    call = call_openai if args.provider == "openai" else call_anthropic
    lock, count, stop = threading.Lock(), {"ok": 0, "failed": 0, "paid_retries": 0}, threading.Event()

    def note(msg):
        with lock:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def work(job):
        e, seed = job
        if stop.is_set():
            return
        text, usage, meta, res, err = None, {}, {}, None, None
        left = {"tries": args.tries, "parse": args.parse_retries, "refusal": args.refusal_retries}
        try:
            parts = build_parts(e, output_path(args.run, e, seed))
            for attempt in range(args.tries + args.parse_retries + args.refusal_retries + 1):
                try:
                    text, usage, meta = call(args, parts)
                    res = parse(text)
                    if res is not None:
                        err = None
                        break
                    err, kind = f"unparsable answer: {text[:300]!r}", "parse"
                except Refusal as ex:
                    err, kind = f"refusal: {ex}", "refusal"
                except ApiError as ex:
                    err, kind = str(ex), "tries"
                    if ex.status in STOP:
                        stop.set()
                    if ex.status in STOP + NO_RETRY:
                        break
                except Exception as ex:   # noqa: BLE001  (network / timeouts / unexpected payloads)
                    err, kind = f"{type(ex).__name__}: {ex}"[:500], "tries"
                left[kind] -= 1
                if left[kind] < (1 if kind == "tries" else 0) or stop.is_set():
                    break
                if kind != "tries":
                    with lock:
                        count["paid_retries"] += 1
                    note(f"{e['id']} seed {seed}: {err[:150]} -> paid retry")
                else:
                    time.sleep(min(60, 2 * 2 ** (args.tries - left[kind] - 1)))
        except Exception as ex:   # noqa: BLE001  (unreadable image etc.)
            err = f"{type(ex).__name__}: {ex}"[:500]
        d = dict(id=e["id"], benchmark=e["benchmark"], seed=seed, ok=res is not None, **(res or {}), raw=text, err=err,
                 usage=usage, provider=args.provider, model=args.model, **meta, prompt_sha=PROMPT_SHA,
                 time=time.strftime("%Y-%m-%d %H:%M:%S"))
        with lock:
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(d) + "\n")
            count["ok" if res else "failed"] += 1
            n = count["ok"] + count["failed"]
            if err or n % 50 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {n}/{len(todo)} (failed {count['failed']}) {e['id']} seed "
                      f"{seed}" + (f": {err[:200]}" if err else ""), flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, todo))
    if stop.is_set():
        sys.exit("stopped: the API rejected the key or the model id (HTTP 401 / 404), see the error above")
    print(f"ok {count['ok']}, failed {count['failed']}, paid retries {count['paid_retries']}"
          + (" (run the same command again to retry the failed ones)" if count["failed"] else ""))


if __name__ == "__main__":
    main()
