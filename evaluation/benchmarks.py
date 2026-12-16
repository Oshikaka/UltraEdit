"""SPRITE and PIE-Bench as lists of edits (plain dicts).

Every edit has the keys
    benchmark, id, image (absolute path of the 512 x 512 source image), source_prompt, target_prompt,
    subject (phrase of the source prompt that names the edited subject; "" if there is none), instruction,
    check (list of yes/no questions whose answer is "yes" for a successful edit), seed (the protocol seed),
    category
and benchmark-specific keys:
    SPRITE      rigid_op, keeps_subject (False for the delete and swap edits, which remove or replace the subject),
                written_for_paper
    PIE-Bench   edit_type, blended_word, mask (run-length encoded edit region; decode with pie_mask)

SPRITE comes from the Hugging Face dataset Oshikaka/SPRITE (gated with automatic approval: accept the terms on the
dataset page and log in with `huggingface-cli login`), or from a local copy of it (`root`).
PIE-Bench is the original release of Ju et al. (PnP-Inversion): a folder that holds `mapping_file.json` and
`annotation_images/`. Its prompts are used with the brackets removed; the subject is the source word of the blended
word (the first two words of a three-word blended word); the check is the VQAScore-style question
'Does this figure show "<target prompt>"?'.
"""
import json
import os
from pathlib import Path

import numpy as np

SPRITE_REPO = "Oshikaka/SPRITE"
SPRITE_REVISION = "679761e05fa7695f3c246eac38e104ad63e55730"   # the dataset version the paper's numbers come from
SPRITE_FILES = ["edits.jsonl", "images.jsonl", "README.md", "images/*"]
BENCHMARKS = ("sprite", "pie")
SEEDS = {"sprite": 0, "pie": 42}   # protocol seeds
PIE_TYPES = {"0": "random", "1": "change_object", "2": "add_object", "3": "delete_object", "4": "change_content",
             "5": "change_pose", "6": "change_color", "7": "change_material", "8": "change_background",
             "9": "change_style"}


def sprite_root(root=None):
    """Folder of the SPRITE dataset: `root` if given, else the Hugging Face copy at SPRITE_REVISION (downloaded on
    first use)."""
    if root:
        return Path(root).expanduser().resolve()
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(SPRITE_REPO, repo_type="dataset", revision=SPRITE_REVISION,
                                      allow_patterns=SPRITE_FILES))
    except Exception as e:   # noqa: BLE001  (gated repo without login, no network, ...)
        raise FileNotFoundError(f"could not get the dataset {SPRITE_REPO} ({type(e).__name__}: {e}). Accept its "
                                "terms on the dataset page and log in with `huggingface-cli login`, or pass a local "
                                "copy with --data") from e


def load_sprite(root=None):
    """The 491 SPRITE edits, in the order of edits.jsonl."""
    root = sprite_root(root)
    path = root / "edits.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: pass the folder of the SPRITE dataset (edits.jsonl, images/)")
    edits = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            e = json.loads(line)
            edits.append(dict(
                benchmark="sprite", id=e["id"], image=str(root / e["image_file"]), source_prompt=e["source_prompt"],
                target_prompt=e["target_prompt"], subject=e.get("subject") or "",
                instruction=e.get("instruction") or "",
                check=list(e["check"]), seed=SEEDS["sprite"], category=e["category"], rigid_op=e.get("rigid_op"),
                keeps_subject=e.get("rigid_op") not in ("delete", "swap"),
                written_for_paper=bool(e.get("written_for_paper"))))
    return edits


def _strip_brackets(prompt):
    return prompt.replace("[", "").replace("]", "").strip()


def _source_word(blended_word):
    """Source word of a PIE-Bench blended word ("cat dog" -> "cat"; "And chair rock" -> "And chair")."""
    w = blended_word.split()
    return " ".join(w[:-1]) if len(w) > 2 else (w[0] if w else "")


def load_pie(root):
    """The 700 PIE-Bench edits, in the order of mapping_file.json. root: the PIE-Bench folder."""
    if not root:
        raise ValueError("PIE-Bench needs the folder of its original release (mapping_file.json, annotation_images/)")
    root = Path(root).expanduser().resolve()
    path = root / "mapping_file.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: pass the PIE-Bench folder (mapping_file.json, annotation_images/)")
    with open(path, encoding="utf-8") as f:
        mapping = json.load(f)
    edits = []
    for key, it in mapping.items():
        target = _strip_brackets(it["editing_prompt"])
        edits.append(dict(
            benchmark="pie", id=f"pie_{key}", image=str(root / "annotation_images" / it["image_path"]),
            source_prompt=_strip_brackets(it["original_prompt"]), target_prompt=target,
            subject=_source_word(it["blended_word"]), instruction=it["editing_instruction"],
            check=[f'Does this figure show "{target}"?'], seed=SEEDS["pie"],
            category=PIE_TYPES[str(it["editing_type_id"])], edit_type=str(it["editing_type_id"]),
            blended_word=it["blended_word"], mask=it["mask"]))
    return edits


def load(benchmark, root=None):
    if benchmark == "sprite":
        return load_sprite(root)
    if benchmark == "pie":
        return load_pie(root)
    raise ValueError(f"unknown benchmark {benchmark!r}; choose from {BENCHMARKS}")


def pie_mask(rle, shape=(512, 512)):
    """PIE-Bench edit region (uint8, 1 = edited) from its run-length encoding, with the image border set to 1, as in
    the PIE-Bench evaluation code."""
    n = shape[0] * shape[1]
    m = np.zeros(n, np.uint8)
    for i in range(0, len(rle), 2):
        m[rle[i]:rle[i] + min(rle[i + 1], n - rle[i])] = 1
    m = m.reshape(shape)
    m[0, :] = m[-1, :] = m[:, 0] = m[:, -1] = 1
    return m


def select(edits, only=None, shard=0, num_shards=1):
    """Edits named in `only` (all if None), then every num_shards-th edit starting at shard."""
    if only:
        ids = {e["id"] for e in edits}
        unknown = [i for i in only if i not in ids]
        if unknown:
            raise ValueError(f"unknown edit id(s): {unknown[:5]}")
        keep = set(only)
        edits = [e for e in edits if e["id"] in keep]
    return edits[shard::num_shards]


def output_path(run, edit, seed=None):
    """<run>/<edit id>/seed<k>.png"""
    return os.path.join(run, edit["id"], f"seed{edit['seed'] if seed is None else seed}.png")


def add_selection_args(ap):
    """--benchmark, --data, --only, --seeds, --shard, --num-shards (shared by the scripts of this folder)."""
    ap.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    ap.add_argument("--data", default=None, help="SPRITE: local copy of the dataset (default: the Hugging Face copy); "
                    "PIE-Bench: the folder with mapping_file.json and annotation_images/ (required)")
    ap.add_argument("--only", nargs="+", help="edit ids to use (default: all)")
    ap.add_argument("--seeds", "--seed", dest="seeds", type=int, nargs="+", default=None,
                    help="output seeds (default: the benchmark's protocol seed: SPRITE 0, PIE-Bench 42)")
    ap.add_argument("--shard", type=int, default=0, help="use every --num-shards-th edit, starting at this one")
    ap.add_argument("--num-shards", "--num_shards", dest="num_shards", type=int, default=1)


def seeds_of(edit, seeds=None):
    """The seeds to use for an edit: `seeds` if given, else the protocol seed."""
    return list(seeds) if seeds else [edit["seed"]]


def check_selection(ap, args):
    """Validate the selection arguments before any model is loaded; returns the selected edits."""
    if args.num_shards < 1 or not 0 <= args.shard < args.num_shards:
        ap.error(f"--shard must be in [0, --num-shards); got {args.shard} of {args.num_shards}")
    if args.benchmark == "pie" and not args.data:
        ap.error("--benchmark pie needs --data <PIE-Bench folder with mapping_file.json and annotation_images/>")
    try:
        edits = load(args.benchmark, args.data)
        return select(edits, args.only, args.shard, args.num_shards)
    except (FileNotFoundError, KeyError, ValueError) as e:
        ap.error(str(e))
