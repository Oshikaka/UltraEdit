"""Per-edit result files of the judges and metrics: one row per (edit id, seed).

A result file `<name>.csv` (or `.jsonl`) may be split into shard files `<name>.shard<i>-of-<n>.csv`; readers take the
file and all its shard files together. Writers only ever add rows: a run on a subset of the edits or seeds keeps the
rows already in the file.
"""
import csv
import glob
import json
import os
import sys


def shard_path(path, shard=0, num_shards=1):
    """`x.csv` -> `x.shard<i>-of-<n>.csv` when the work is split into shards."""
    if num_shards == 1:
        return path
    stem, ext = os.path.splitext(path)
    return f"{stem}.shard{shard}-of-{num_shards}{ext}"


def family(path):
    """The file and its shard files that exist."""
    stem, ext = os.path.splitext(path)
    return ([path] if os.path.exists(path) else []) + sorted(glob.glob(f"{glob.escape(stem)}.shard*-of-*{ext}"))


def key(row):
    return row["id"], int(row["seed"])


def read_csv(path, all_shards=True):
    """{(id, seed): row} from a CSV and (all_shards) its shard files. A row that appears in two files with different
    values is reported; the later file wins."""
    rows = {}
    for f in (family(path) if all_shards else [path] if os.path.exists(path) else []):
        with open(f, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                k = key(r)
                if k in rows and rows[k] != r:
                    print(f"warning: {k} has different values in two files of {path}; using {f}", file=sys.stderr)
                rows[k] = r
    return rows


def write_csv(path, rows, columns):
    """Write {(id, seed): row} sorted by (id, seed); atomic; nothing is written for no rows."""
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    os.replace(path + ".tmp", path)


def read_jsonl(path, all_shards=True):
    """The JSON lines of a file and (all_shards) its shard files; a line cut off by a killed run is skipped."""
    out = []
    for f in (family(path) if all_shards else [path] if os.path.exists(path) else []):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out
