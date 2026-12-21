"""Read run records from results.jsonl or Parquet tables.

Only completed and diverged runs count. Divergence means a NaN loss or final
accuracy at most 1.5 times chance at completion. Incomplete runs without a NaN
are classified as timeouts or infrastructure failures. For files with multiple
attempts, use the last attempt and map legacy keys with the trainer's resolver.
"""
import glob
import json
import math
import os

from domainbed.config import IGNORED_KEYS

CLASSES = {"CIFAR10": 10, "CIFAR100": 100, "TinyImageNet200": 200, "ImageNette": 10, "ImageNet": 1000}
STATUSES = ("completed", "diverged", "infrastructure", "timeout", "missing")
COUNTED = ("completed", "diverged")


def protocol_of(hparams):
    lp = hparams.get("label_protocol")
    if lp in ("hard", "kd"):
        return lp
    return "kd" if hparams.get("knowledge_distillation") else "hard"


def classify(final_acc, last_epoch, epochs, losses, n_classes, timed_out=False, stopped_by_nan=False):
    if final_acc is None or last_epoch is None:
        return "missing"
    nan = stopped_by_nan or any(l is not None and isinstance(l, float) and math.isnan(l) for l in (losses or []))
    if nan:
        return "diverged"
    complete = last_epoch >= epochs  # the last step is always evaluated at the requested epoch
    if not complete:
        return "timeout" if timed_out else "infrastructure"   # interrupted, whatever its accuracy was at the interruption
    return "diverged" if final_acc <= 1.5 / n_classes else "completed"


def split_attempts(lines):
    attempts, cur = [], []
    for r in lines:
        if cur and r.get("step", 0) <= cur[-1].get("step", 0):
            attempts.append(cur); cur = []
        cur.append(r)
    if cur:
        attempts.append(cur)
    return attempts


def clean_hparams(h):
    """The stored configuration with the trainer's key mapping applied and the ignored legacy keys dropped."""
    from domainbed.config import _map_legacy
    mapped = _map_legacy(dict(h), [])
    return {k: v for k, v in mapped.items() if k not in IGNORED_KEYS}


def from_run_dir(path, timed_out=False):
    """The record of one run directory (the last attempt of its results.jsonl)."""
    f = os.path.join(path, "results.jsonl")
    if not os.path.exists(f):
        return dict(key=None, status="missing", source=path)
    lines = []
    for l in open(f):
        try:
            lines.append(json.loads(l))
        except ValueError:
            pass
    if not lines:
        return dict(key=None, status="missing", source=path)
    att = split_attempts(lines)[-1]
    args, hp = att[0].get("args", {}), att[0].get("hparams", {})
    epochs = int(args.get("stop_epoch") or args.get("epochs", hp.get("epochs", 0)))   # a --stop_epoch run is complete at its stop
    accs = [r.get("env1_in_acc") for r in att]
    final = accs[-1]
    ds = args.get("dataset") or hp.get("dataset")
    n_classes = CLASSES.get(ds, 10)
    status = classify(final, att[-1].get("epoch"), epochs, [r.get("loss") for r in att], n_classes, timed_out)
    return dict(key=(int(args["hparams_seed"]), int(args["trial_seed"])), dataset=ds, label_protocol=protocol_of(hp),
                recipe=hp.get("recipe"), epochs=epochs, final_acc=final, last_epoch=att[-1].get("epoch"), n_classes=n_classes,
                status=status, hparams=clean_hparams(hp), seed=args.get("seed"), source=path, n_attempts=len(split_attempts(lines)))


def from_directory_tree(root, timed_out=False):
    """Every run directory under root (any depth) that holds a results.jsonl."""
    recs = []
    for d, _, files in os.walk(root):
        if "results.jsonl" in files:
            recs.append(from_run_dir(d, timed_out))
    return recs


def from_parquet(paths, families=None, cells=None, columns_extra=()):
    """Records from the raw-results dataset's `runs` tables (last attempt of every content), optionally filtered.
    The planned length is the run's `stop_epoch` argument when it has one (read from `args_json`), else `epochs_budget`:
    the same rule as from_run_dir, so that a schedule stopped early on purpose is complete at its stop in both readers."""
    import pyarrow.parquet as pq
    cols = ["family", "cell", "dataset", "method", "model", "ipc", "epochs_budget", "hparams_seed", "trial_seed", "seed",
            "content_id", "attempt_index", "n_attempts", "final_acc", "last_epoch", "complete", "hparams_json", "args_json", "loss", "source_path"]
    cols += [c for c in columns_extra if c not in cols]
    recs = []
    for p in paths if isinstance(paths, (list, tuple)) else sorted(glob.glob(os.path.join(paths, "data", "runs", "*.parquet"))):
        t = pq.read_table(p, columns=cols)
        for r in t.to_pylist():
            if families and r["family"] not in families:
                continue
            if cells and r["cell"] not in cells:
                continue
            if r["attempt_index"] != r["n_attempts"] - 1:
                continue
            hp = json.loads(r["hparams_json"]) if r["hparams_json"] else {}
            try:
                args = json.loads(r["args_json"]) if r.get("args_json") else {}
            except ValueError:
                args = {}
            n_classes = CLASSES.get(r["dataset"], 10)
            planned = int(args.get("stop_epoch") or r["epochs_budget"] or 0)
            status = classify(r["final_acc"], r["last_epoch"], planned, r["loss"], n_classes)
            recs.append(dict(key=(int(r["hparams_seed"]), int(r["trial_seed"])), dataset=r["dataset"], method=r["method"], model=r["model"],
                             ipc=r["ipc"], family=r["family"], cell=r["cell"], label_protocol=protocol_of(hp), recipe=hp.get("recipe"),
                             epochs=planned, final_acc=r["final_acc"], last_epoch=r["last_epoch"], n_classes=n_classes,
                             status=status, hparams=clean_hparams(hp), seed=r["seed"], source=r["source_path"],
                             **{c: r[c] for c in columns_extra}))
    # A legacy NATS export contains nested copies of some run directories.
    # Keep distinct reruns so that the pairing step can report ambiguous keys.
    sources = {r["source"]: r for r in recs if r["family"] == "nats"}
    def nested_copy(r):
        path = r["source"]
        if r["family"] != "nats" or not path or "/output/output/" not in path:
            return False
        original = path.replace("/output/output/", "/output/")
        return dict(r, source=original) == sources.get(original)
    return [r for r in recs if not nested_copy(r)]


def counts(records):
    out = {s: 0 for s in STATUSES}
    for r in records:
        out[r["status"]] += 1
    return out
