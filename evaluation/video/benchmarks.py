"""FiVE-Bench, NRVBench and the IVEBench motion subset as lists of edits (plain dicts), with their source clips.

Every edit has the keys
    benchmark, id, clip (source video name), category, source_prompt, target_prompt,
    subject / subject_target (phrases that seed the editor's region; also the tracking phrases of the background metric),
    instruction, check (list of yes/no questions whose answer is "yes" for a successful edit), seeds (protocol seeds),
    raw (the benchmark's own entry, verbatim)
and, for the IVEBench motion subset, mc = {"source": ..., "target": ..., "target_letter": "A" | "B"} (the two motion
phrases of the action-success question and the option letter of the target in its fixed order).

Source clips are converted exactly as in the paper's runs:
    FiVE-Bench   the first 41 frames of videos/<video>.mp4 (OpenCV decoding, 16 fps), cv2.resize to 832 x 480
                 (stretched, INTER_LINEAR), cut to 4k + 1 frames (7 videos are shorter: 25, 33 or 37 frames).
    NRVBench     the first 41 native frames (30 fps, not resampled) of videos/<video>.mp4, stretched to 832 x 480.
    IVEBench     59 of the 64 short subject-motion videos: a 41-frame window on a 16 fps time axis (nearest native frame;
                 clips shorter than 2.5 s are spread over 41 frames), a fixed 832:480 crop, cv2.resize with INTER_AREA.
                 Window, crop and prompts are in data/ivebench_motion.yaml; the prompts were rewritten so that the source
                 and target prompts differ in one slot and describe only what the window shows (the instruction is
                 IVEBench's own).
Converted clips are cached as <data>/<benchmark>/frames/<clip>.npy (uint8, (F, 480, 832, 3)).

Data come from the benchmarks' Hugging Face datasets (`download`):
    FiVE-Bench   LIMinghan/FiVE-Fine-Grained-Video-Editing-Benchmark (videos, images, bmasks, edit_prompt)
    NRVBench     NRVBench/nrvbench-review, folder NR_Benchmark_data_v1 (videos, images, bmasks, Edit_prompt)
    IVEBench     Coraxor/IVEBench, the 59 files ivebenchdb_mp4_short/short_XXXX.mp4 listed in data/ivebench_motion.yaml
"""
import json
import os
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARKS = ("five", "nrvbench", "ivebench")
SEEDS = {"five": [0], "nrvbench": [0], "ivebench": [0, 1, 2]}       # protocol seeds (IVEBench: three runs per edit)
W, H, NMAX = 832, 480, 41
HF = {   # repo id, revision the paper's data match, files
    "five": ("LIMinghan/FiVE-Fine-Grained-Video-Editing-Benchmark", "be3604dadf40579fe55e44f43477eef90aebab81",
             ["edit_prompt/*", "videos.zip", "images.zip", "bmasks.zip"]),
    "nrvbench": ("NRVBench/nrvbench-review", "080fcc30d1124b56d7251f0c7bd6df1aee9781c5", ["NR_Benchmark_data_v1/*"]),
    "ivebench": ("Coraxor/IVEBench", "1e6cb655c0a537f6093edcf18e2607fb03e76734", None),
}
FIVE_TYPES = {1: "rigid_swap", 2: "nonrigid_swap", 3: "color", 4: "material", 5: "add", 6: "remove"}
NRV_TYPES = {1: "asb", 2: "cts", 3: "dso", 4: "gsf", 5: "hff", 6: "lfs"}


# ------------------------------------------------------------------ locations and download
def data_root(data=None):
    """Folder that holds the benchmark downloads: `data`, else $ULTRAEDIT_VIDEO_BENCH, else ./video_benchmarks."""
    return os.path.abspath(data or os.environ.get("ULTRAEDIT_VIDEO_BENCH") or "video_benchmarks")


def bench_dir(benchmark, data=None):
    """FiVE: <data>/five (videos/, images/, bmasks/, edit_prompt/); NRVBench: <data>/nrvbench/NR_Benchmark_data_v1;
    IVEBench: <data>/ivebench (ivebenchdb_mp4_short/)."""
    root = data_root(data)
    if benchmark == "nrvbench":
        return os.path.join(root, "nrvbench", "NR_Benchmark_data_v1")
    return os.path.join(root, benchmark)


def _ivebench_manifest():
    import yaml
    with open(os.path.join(HERE, "data", "ivebench_motion.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def download(benchmark, data=None):
    """Download a benchmark from Hugging Face into data_root(data) (FiVE's zip files are extracted)."""
    from huggingface_hub import snapshot_download
    repo, rev, patterns = HF[benchmark]
    root = os.path.join(data_root(data), benchmark)
    if benchmark == "ivebench":
        patterns = [c["file"] for c in _ivebench_manifest()["clips"]]
    snapshot_download(repo, repo_type="dataset", revision=rev, allow_patterns=patterns, local_dir=root)
    if benchmark == "five":
        for z in ("videos", "images", "bmasks"):
            if not os.path.isdir(os.path.join(root, z)):
                with zipfile.ZipFile(os.path.join(root, f"{z}.zip")) as f:
                    f.extractall(root)
    if benchmark == "ivebench":
        check_ivebench_files(data)
    return bench_dir(benchmark, data)


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_ivebench_files(data=None):
    """SHA-256 of the 59 IVEBench videos against data/ivebench_motion.yaml (raises on a mismatch)."""
    root = bench_dir("ivebench", data)
    bad = [c["file"] for c in _ivebench_manifest()["clips"] if _sha256(os.path.join(root, c["file"])) != c["sha256"]]
    if bad:
        raise RuntimeError(f"IVEBench files differ from the ones the evaluation was defined on: {bad}")


# ------------------------------------------------------------------ edits
def load_five(data=None):
    """FiVE-Bench, 419 edits on 100 videos (6 types: rigid_swap, nonrigid_swap, color, material, add, remove).
    id = <video>__<type>. The subject is FiVE's source_object, taken from the first edit (by type) of the video that
    has the same source prompt and source object; subject_target is the edit's target_object."""
    root = bench_dir("five", data)
    entries = []
    for k in range(1, 7):
        path = os.path.join(root, "edit_prompt", f"edit{k}_FiVE.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found: download FiVE-Bench first (--download) or pass --data")
        with open(path, encoding="utf-8") as f:
            for e in json.load(f):
                entries.append(e)
    entries.sort(key=lambda e: (e["video_name"], e["editing_type_id"]))
    first = {}
    edits = []
    for e in entries:
        group = (e["video_name"], e["source_prompt"], e["source_object"].strip().lower())
        first.setdefault(group, e["source_object"])
        typ = FIVE_TYPES[e["editing_type_id"]]
        edits.append(dict(
            benchmark="five", id=f"{e['video_name']}__{typ}", clip=e["video_name"], category=typ,
            source_prompt=e["source_prompt"], target_prompt=e["target_prompt"], subject=first[group],
            subject_target=e["target_object"], instruction=e["instruction"], check=[e["target_yes_no_question"]],
            seeds=SEEDS["five"], raw=e))
    return edits


def nrvbench_subjects():
    """{video: (subject, subject_target)}: the subject phrases of NRVBench's prompts (its source_object /
    target_object are actions or states). Fixed rule, applied once before any method was run: the subject of the first
    sentence of each prompt from a dependency parse (spaCy en_core_web_lg 3.8): the direct object of a 'show / depict /
    capture / feature' root verb, else the root's subject, else the root noun, else the first noun chunk; shot words
    (shot, view, close-up, ...) are followed through 'of'; compound modifiers are kept; lower case."""
    with open(os.path.join(HERE, "data", "nrvbench_subjects.json"), encoding="utf-8") as f:
        return {k: tuple(v) for k, v in json.load(f).items()}


def load_nrvbench(data=None):
    """NRVBench v1, 180 edits (one per video; 30 in each category asb, cts, dso, gsf, hff, lfs). id = <video>."""
    root = bench_dir("nrvbench", data)
    subj = nrvbench_subjects()
    edits = []
    for k in range(1, 7):
        path = os.path.join(root, "Edit_prompt", f"edit{k}_NR_v1.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found: download NRVBench first (--download) or pass --data")
        with open(path, encoding="utf-8-sig") as f:
            for e in json.load(f):
                v = e["video_name"]
                s, st = subj[v]
                edits.append(dict(
                    benchmark="nrvbench", id=v, clip=v, category=NRV_TYPES[k], source_prompt=e["source_prompt"],
                    target_prompt=e["target_prompt"], subject=s, subject_target=st, instruction=e["instruction"],
                    check=[e["target_yes_no_question"]], seeds=SEEDS["nrvbench"], raw=e))
    return edits


def load_ivebench(data=None):
    """IVEBench short subject-motion entries, 59 edits (id = IVEBench video name, e.g. short_0027)."""
    edits = []
    for c in _ivebench_manifest()["clips"]:
        edits.append(dict(
            benchmark="ivebench", id=c["id"], clip=c["id"], category=c["type"], source_prompt=c["source_prompt"],
            target_prompt=c["target_prompt"], subject=c["subject"], subject_target=c["subject_target"],
            instruction=c["instruction"], check=[c["check"]], mc=dict(c["mc"]), seeds=SEEDS["ivebench"],
            multi_subject=c["multi_subject"], raw=c))
    return edits


def load(benchmark, data=None):
    if benchmark == "five":
        return load_five(data)
    if benchmark == "nrvbench":
        return load_nrvbench(data)
    if benchmark == "ivebench":
        return load_ivebench(data)
    raise ValueError(f"unknown benchmark {benchmark!r}; choose from {BENCHMARKS}")


# ------------------------------------------------------------------ source clips
def _read_first(path, n):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(f, (W, H)), cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _read_indices(path, idx):
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    want, out, i = set(idx), {}, 0
    while len(out) < len(want):
        ok, im = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = im[..., ::-1].copy()
        i += 1
    cap.release()
    return [out[j] for j in idx]


def convert_clip(edit, data=None):
    """The source frames of an edit, converted as in the paper's runs: uint8 (F, 480, 832, 3)."""
    import cv2
    b, root = edit["benchmark"], bench_dir(edit["benchmark"], data)
    if b == "five":
        fr = _read_first(os.path.join(root, "videos", edit["clip"] + ".mp4"), NMAX)
        return np.stack(fr[:4 * ((len(fr) - 1) // 4) + 1])
    if b == "nrvbench":
        fr = _read_first(os.path.join(root, "videos", edit["clip"] + ".mp4"), NMAX)
        if len(fr) != NMAX:
            raise RuntimeError(f"{edit['clip']}: {len(fr)} frames, expected {NMAX}")
        return np.stack(fr)
    c = edit["raw"]
    x, y, w, h = c["crop"]
    fr = _read_indices(os.path.join(root, c["file"]), c["frames"])
    return np.stack([cv2.resize(im[y:y + h, x:x + w], (W, H), interpolation=cv2.INTER_AREA) for im in fr])


def source_file(edit, data=None):
    """The benchmark file a source clip is converted from (videos/<clip>.mp4, or the IVEBench video)."""
    root = bench_dir(edit["benchmark"], data)
    if edit["benchmark"] == "ivebench":
        return os.path.join(root, edit["raw"]["file"])
    return os.path.join(root, "videos", edit["clip"] + ".mp4")


def source_available(edit, data=None):
    """True if the converted clip is cached or its benchmark file exists."""
    cached = os.path.join(data_root(data), edit["benchmark"], "frames", edit["clip"] + ".npy")
    return os.path.exists(cached) or os.path.exists(source_file(edit, data))


def _atomic_save(path, arr):
    """Write through a unique temporary file (several processes or threads may cache the same clip)."""
    import tempfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".npy", dir=os.path.dirname(path))
    with os.fdopen(fd, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def source_frames(edit, data=None):
    """Converted source frames, cached in <data>/<benchmark>/frames/<clip>.npy."""
    p = os.path.join(data_root(data), edit["benchmark"], "frames", edit["clip"] + ".npy")
    if os.path.exists(p):
        return np.load(p)
    fr = convert_clip(edit, data)
    _atomic_save(p, fr)
    return fr


def source_mask(edit, n_frames, data=None):
    """The benchmark's own subject mask of the source clip (FiVE, NRVBench) at 832 x 480, bool (F, 480, 832), nearest
    neighbour; None for IVEBench (no masks; the background metric tracks the subject instead)."""
    import cv2
    b, root = edit["benchmark"], bench_dir(edit["benchmark"], data)
    if b == "ivebench":
        return None
    p = os.path.join(data_root(data), b, "masks", edit["clip"] + ".npy")
    if os.path.exists(p):
        return np.load(p)
    ms = []
    for i in range(n_frames):
        f = (os.path.join(root, "bmasks", edit["clip"], f"{i + 1:05d}.jpg") if b == "five"
             else os.path.join(root, "bmasks", edit["clip"], f"{i:05d}.png"))
        m = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(f)
        ms.append(cv2.resize((m > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool))
    ms = np.stack(ms)
    _atomic_save(p, ms)
    return ms


# ------------------------------------------------------------------ selection (shared by the scripts of this folder)
def select(edits, only=None, shard=0, num_shards=1):
    """Edits named in `only` (all if None), then every num_shards-th source clip starting at `shard` (all edits of a
    clip stay in one shard, so its latent is encoded once)."""
    if only:
        ids = {e["id"] for e in edits}
        unknown = [i for i in only if i not in ids]
        if unknown:
            raise ValueError(f"unknown edit id(s): {unknown[:5]}")
        keep = set(only)
        edits = [e for e in edits if e["id"] in keep]
    clips = list(dict.fromkeys(e["clip"] for e in edits))[shard::num_shards]
    keep = set(clips)
    return [e for e in edits if e["clip"] in keep]


def output_path(run, edit, seed, ext="mp4"):
    """<run>/<edit id>/seed<k>.<ext>"""
    return os.path.join(run, edit["id"], f"seed{seed}.{ext}")


def add_selection_args(ap):
    """--benchmark, --data, --download, --only, --shard, --num-shards."""
    ap.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    ap.add_argument("--data", default=None, help="folder of the benchmark downloads (default: $ULTRAEDIT_VIDEO_BENCH, "
                    "else ./video_benchmarks)")
    ap.add_argument("--download", action="store_true", help="download the benchmark from Hugging Face first")
    ap.add_argument("--only", nargs="+", metavar="ID", help="edit ids to use (default: all)")
    ap.add_argument("--shard", type=int, default=0, help="use every --num-shards-th source clip, starting at this one")
    ap.add_argument("--num-shards", "--num_shards", dest="num_shards", type=int, default=1)


def check_selection(ap, args):
    """Validate the selection arguments before any model is loaded; returns the selected edits."""
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        ap.error(f"--shard must be in [0, --num-shards); got {args.shard} of {args.num_shards}")
    if args.download:
        download(args.benchmark, args.data)
    try:
        edits = load(args.benchmark, args.data)
        return select(edits, args.only, args.shard, args.num_shards)
    except (FileNotFoundError, KeyError, ValueError) as e:
        ap.error(str(e))
