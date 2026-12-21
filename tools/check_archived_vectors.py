"""Check resolved hyperparameters and run seeds against the last recorded attempts.

Provide matching lists of methods, IPC values, epoch counts and JSON files.
For NATS, also compare the topology and augmentation choices.
"""
import argparse
import glob
import json
import os
import sys
import warnings

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from domainbed import config                     # noqa: E402
from domainbed.hparams_registry import SEARCHED  # noqa: E402
from domainbed.lib import misc                   # noqa: E402

COLS = ["family", "dataset", "method", "ipc", "epochs_budget", "hparams_seed", "trial_seed", "seed", "hparams_json", "attempt_index", "n_attempts"]


def archived(raw, dataset, method, ipc, epochs, families=None):
    out = {}
    for f in sorted(glob.glob(os.path.join(raw, "data", "runs", "*.parquet"))):
        fam = os.path.basename(f).rsplit("-", 1)[0]
        if families and fam not in families:
            continue
        t = pq.read_table(f, columns=COLS).to_pydict()
        for i in range(len(t["family"])):
            if (t["dataset"][i], t["method"][i]) != (dataset, method) or t["ipc"][i] != ipc or float(t["epochs_budget"][i] or 0) != float(epochs):
                continue
            if t["attempt_index"][i] != t["n_attempts"][i] - 1:
                continue
            out[(t["hparams_seed"][i], t["trial_seed"][i])] = dict(seed=t["seed"][i], hp=json.loads(t["hparams_json"][i]), family=t["family"][i])
    return out


def compare(dataset, cell, epochs, records, allow, allow_override):
    bad = []
    for (h, tr), rec in sorted(records.items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            hp, _ = config.resolve(dataset, h, tr, cell, epochs, allow_override=allow_override)
        old = config._map_legacy(rec["hp"], [])
        keys = set(SEARCHED).intersection(old)
        if hp["model"] == "nats" or old.get("model") == "nats":
            keys.update(("model", "NAS_seed", "augment_type", "mix_type"))
            if "normalize_stats" in old:
                keys.add("normalize_stats")
        diff = {k: (old.get(k, "<missing>"), hp.get(k)) for k in sorted(keys - allow)
                if k not in old or _norm(old[k]) != _norm(hp.get(k))}
        seed = misc.seed_hash(dataset, "ERM", [1], h, tr)
        if rec["seed"] is not None and int(rec["seed"]) != seed:
            diff["seed"] = (rec["seed"], seed)
        if diff:
            bad.append(((h, tr), diff))
    return bad


def _norm(v):
    if isinstance(v, str) and v in ("True", "False"):
        return v == "True"
    if isinstance(v, float) and v == int(v) and abs(v) < 1e12:
        return v
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True); ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", nargs="+", required=True); ap.add_argument("--ipc", nargs="+", type=int, required=True); ap.add_argument("--epochs", nargs="+", type=int, required=True)
    ap.add_argument("--cell", nargs="+", required=True); ap.add_argument("--family", nargs="*", default=None)
    ap.add_argument("--allow", nargs="*", default=[], help="keys to exclude from comparison")
    ap.add_argument("--allow-override", action="store_true")
    ap.add_argument("--allow-missing", action="store_true", help="warn when a requested cell has no archived runs")
    a = ap.parse_args()
    assert len(a.method) == len(a.ipc) == len(a.epochs) == len(a.cell), "give one --method/--ipc/--epochs/--cell per cell"
    total_bad = 0; missing = 0
    for m, ipc, ep, cell in zip(a.method, a.ipc, a.epochs, a.cell):
        recs = archived(a.raw, a.dataset, m, ipc, ep, a.family)
        if not recs:
            missing += 1; print(f"{a.dataset} {m} IPC {ipc} e{ep}: no archived runs found" + ("" if a.allow_missing else " (failure; --allow-missing to accept)")); continue
        bad = compare(a.dataset, cell, ep, recs, set(a.allow), a.allow_override)
        fams = sorted({r["family"] for r in recs.values()})
        print(f"{a.dataset} {m} IPC {ipc} e{ep} ({', '.join(fams)}): {len(recs)} archived keys, {len(bad)} differ" + (f"; first: {bad[0]}" if bad else ""))
        total_bad += len(bad)
    sys.exit(1 if total_bad or (missing and not a.allow_missing) else 0)
