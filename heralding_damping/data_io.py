"""Reading and writing the outputs of the scans.

A scan writes name.jsonl, one JSON record per line.  The repository stores the large outputs compressed as
name.jsonl.gz.  read_jsonl(path) reads the uncompressed file if it exists (for example after a rerun) and the
compressed copy otherwise; with fresh=True it requires the uncompressed file.

Output names include their folder (data/, logs/, tables/, figures/).  Outputs go to that folder of the
repository, or to the same subfolder of the folder given by the environment variable HD_OUTDIR.  The variable
HD_LIMIT restricts every scan to its first HD_LIMIT items.  Both are used by smoke_test.py, which reruns a few items
of every scan in a temporary folder and compares them with the stored data."""
import glob
import gzip
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository folder
DATA = os.path.join(REPO, "data")                                     # stored data (JSON, JSON lines)


def repo_path(*parts):
    """Path of a file of the repository, e.g. repo_path("data", "bench_newton.json")."""
    return os.path.join(REPO, *parts)


def read_jsonl(path, fresh=False):
    """All records of path or, unless fresh=True, of path + '.gz' if path does not exist."""
    for f in ((path,) if fresh else (path, path + ".gz")):
        if os.path.exists(f):
            with (gzip.open if f.endswith(".gz") else open)(f, "rt") as fh:
                return [json.loads(line) for line in fh if line.strip()]
    raise FileNotFoundError(path if fresh else f"{path} (or {path}.gz)")


def glob_jsonl(pattern):
    """Sorted paths (without a .gz suffix) of the JSON-lines files matching pattern, compressed or not."""
    found = glob.glob(pattern) + glob.glob(pattern + ".gz")
    return sorted({f[:-3] if f.endswith(".gz") else f for f in found})


def output_path(name):
    """Path for an output file: REPO/name, or HD_OUTDIR/name if that variable is set (name such as
    "data/x.jsonl").  Creates the folder."""
    path = os.path.join(os.environ.get("HD_OUTDIR") or REPO, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def limit(items):
    """The first HD_LIMIT items (all items if HD_LIMIT is not set)."""
    k = os.environ.get("HD_LIMIT")
    items = list(items)
    return items if not k else items[:int(k)]


def limit_count(n):
    """min(n, HD_LIMIT)."""
    k = os.environ.get("HD_LIMIT")
    return n if not k else min(n, int(k))


def write_json(obj, name, **kw):
    """Write obj as JSON to output_path(name); refuses to write an empty result."""
    if obj is None or (hasattr(obj, "__len__") and len(obj) == 0):
        raise ValueError(f"refusing to write an empty result to {name}")
    path = output_path(name)
    with open(path, "w") as fh:
        json.dump(obj, fh, **kw)
    return path
