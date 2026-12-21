"""Pairing of distilled and full-data runs, and the consistency of a cell.

The configuration key is (hparams_seed, trial_seed). The full-data run can be reused across label
protocols. For NAS, both sides must also agree on the topology and both augmentation switches.

    pools = pair(distilled_records, full_records)          -> {trial_seed: (o, d)} over counted pairs
    result = cell_consistency(distilled_records, full_records, k=10)
"""
from collections import defaultdict

from domainbed.analysis import metrics as M
from domainbed.analysis.records import COUNTED, counts


def group_by_protocol(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r.get("label_protocol"), r.get("recipe"))].append(r)
    return dict(groups)


def _index(records, side):
    idx = {}
    for r in records:
        if r.get("key") is None:
            continue
        if r["key"] in idx:
            raise ValueError(f"duplicate {side} run for configuration {r['key']}: {idx[r['key']]['source']} and {r['source']}")
        idx[r["key"]] = r
    return idx


def _matched(distilled, full, require_same_hparams=True):
    protocols = {r.get("label_protocol") for r in distilled}
    if len(protocols) > 1:
        raise ValueError(f"the distilled runs mix label protocols {protocols}; group them first (group_by_protocol)")
    if any(r.get("label_protocol") == "kd" for r in full):
        raise ValueError("the full-data side must be hard-label runs")
    D, F = _index(distilled, "distilled"), _index(full, "full-data")
    pools, dropped = defaultdict(list), defaultdict(int)
    datasets = {r["dataset"] for r in (*D.values(), *F.values()) if r.get("dataset")}
    if len(datasets) > 1:
        raise ValueError(f"cannot pair different datasets: {sorted(datasets)}")
    modes = {r["hparams"].get("model") == "nats" for r in (*D.values(), *F.values())}
    if len(modes) > 1:
        raise ValueError("cannot mix NATS and HPO runs")
    nas = True in modes
    for key in sorted(set(D) & set(F)):
        d, f = D[key], F[key]
        if d["status"] not in COUNTED or f["status"] not in COUNTED:
            dropped[f"{d['status']}/{f['status']}"] += 1
            continue
        dh, fh = d["hparams"], f["hparams"]
        if nas:
            if d.get("seed") is not None and f.get("seed") is not None and d["seed"] != f["seed"]:
                raise ValueError(f"configuration {key}: training seeds differ")
            for h in (dh, fh):
                if h.get("NAS_seed") is None or h.get("augment_type") not in ("dsa", "PadCropFlip") or \
                        "mix_type" not in h or h["mix_type"] not in (None, "mixup"):
                    raise ValueError(f"configuration {key}: invalid or missing NAS topology or augmentation")
            for k in ("NAS_seed", "augment_type", "mix_type"):
                if dh[k] != fh[k]:
                    raise ValueError(f"configuration {key}: {k} differs between the sides ({dh[k]} vs {fh[k]})")
        if require_same_hparams:
            same = ("lr", "optim", "batch_size", "scheduler", "weight_decay", "model")
            if nas:
                same += ("normalize_stats", "use_amp", "no_bias_decay")
            else:
                same += ("model_name", "mix_type", "augment_type")
            for k in same:
                if k in dh and k in fh and dh[k] != fh[k]:
                    raise ValueError(f"configuration {key}: {k} differs between the sides ({dh[k]} vs {fh[k]})")
        pools[key[1]].append((f["final_acc"], d["final_acc"], dh.get("augment_type") == "dsa",
                              dh.get("mix_type") == "mixup"))
    return pools, dict(dropped), nas


def _accuracies(pools):
    return {seed: ([r[0] for r in rows], [r[1] for r in rows]) for seed, rows in pools.items()}


def pair(distilled, full, require_same_hparams=True):
    """Return matched full and distilled accuracies for each trial."""
    pools, pair.last_dropped, _ = _matched(distilled, full, require_same_hparams)
    return _accuracies(pools)


def cell_consistency(distilled, full, k=M.K, n_classes=None):
    """Metrics per trial seed and their mean over the seeds, with the inclusion counts of both sides."""
    pools, dropped, nas = _matched(distilled, full)
    n_classes = n_classes or (distilled[0]["n_classes"] if distilled else None)
    if nas:
        out = M.nas_summary(pools)
    else:
        out = M.per_seed_mean(_accuracies(pools), k, n_classes) if pools else dict(n_seeds=0, n_pairs=0)
    out.update(distilled_counts=counts(distilled), full_counts=counts(full), dropped_pairs=dropped,
               label_protocol=distilled[0].get("label_protocol") if distilled else None,
               recipe=distilled[0].get("recipe") if distilled else None)
    return out
