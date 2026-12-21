"""Rank paired full-data (o) and distilled (d) accuracies in descending order.

Stable sorting breaks ties in input order. Sort by hparams_seed and trial_seed first.

  rho        Spearman over all HPO pairs, or a size-weighted mean within NAS augmentation groups.
  rho_joint  Spearman across all NAS candidates, including their augmentation choices.
  NDCG@k     DCG@k / IDCG@k with rel_i the full-data accuracy of the configuration the distilled set ranks i-th and
             the discount 1 / log2(i + 1).
  Overlap@k  |top-k by distilled accuracy  ∩  top-k by full-data accuracy| / k.
  MRR@k      mean over the distilled top k of 1 / r_i, r_i the configuration's rank by full-data accuracy (max H_k / k).
  rho_v      Spearman over the viable configurations: full-data accuracy at least twice the chance level 1 / C.
  chance     expected NDCG, Overlap and MRR of a random ranking of the same full-data accuracies.
"""
import math

import numpy as np
from scipy.stats import spearmanr

K = 10


def _arr(x):
    return np.asarray(x, dtype=float)


def spearman(o, d):
    o, d = _arr(o), _arr(d)
    if len(o) < 3:
        return float("nan")
    r = spearmanr(o, d)
    return float(r.statistic if hasattr(r, "statistic") else r[0])


def ndcg_at_k(o, d, k=K):
    o, d = _arr(o), _arr(d)
    by_d, by_o = np.argsort(-d, kind="stable"), np.argsort(-o, kind="stable")
    disc = 1 / np.log2(np.arange(2, k + 2))
    kk = min(k, len(o))
    return float((o[by_d[:kk]] * disc[:kk]).sum() / (o[by_o[:kk]] * disc[:kk]).sum())


def overlap_at_k(o, d, k=K):
    o, d = _arr(o), _arr(d)
    by_d, by_o = np.argsort(-d, kind="stable"), np.argsort(-o, kind="stable")
    return len(set(by_d[:k]) & set(by_o[:k])) / min(k, len(o))


def mrr_at_k(o, d, k=K):
    """Mean of 1 / r_i over the distilled top k (not 1 / min r_i)."""
    o, d = _arr(o), _arr(d)
    by_d, by_o = np.argsort(-d, kind="stable"), np.argsort(-o, kind="stable")
    rank = np.empty(len(o), int); rank[by_o] = np.arange(1, len(o) + 1)
    return float(np.mean([1.0 / rank[i] for i in by_d[:k]]))


def metrics(o, d, k=K, n_classes=None):
    """All metrics of one pool of pairs; rho_v needs the number of classes."""
    out = dict(rho=spearman(o, d), ndcg=ndcg_at_k(o, d, k), overlap=overlap_at_k(o, d, k), mrr=mrr_at_k(o, d, k), n=len(o))
    if n_classes:
        o_, d_ = _arr(o), _arr(d)
        v = o_ >= 2.0 / n_classes
        out["rho_v"] = spearman(o_[v], d_[v]) if v.sum() >= 3 else float("nan")
        out["n_viable"] = int(v.sum())
    return out


def chance(o, k=K):
    """Expected NDCG@k, Overlap@k and MRR@k of a random ranking of configurations with full-data accuracies o."""
    o = np.sort(_arr(o))[::-1]
    n = len(o)
    k = min(k, n)
    disc = 1 / np.log2(np.arange(2, k + 2))
    return dict(rho=0.0, ndcg=float(o.mean() * disc.sum() / (o[:k] * disc).sum()), overlap=k / n,
                mrr=float(np.sum(1 / np.arange(1, n + 1)) / n), mrr_max=float(sum(1 / i for i in range(1, k + 1)) / k))


def nas_summary(trials):
    """Compare NAS rankings within each trial, then average trials equally.

    Each entry is a list of (full accuracy, distilled accuracy, DSA, Mixup).
    A topology may occur in several sampled configurations. Keep each pair.
    Compute each NAS correlation with at least five observations.
    """
    names = {(False, False): "plain", (True, False): "dsa",
             (False, True): "mixup", (True, True): "dsa_mixup"}
    rows = {}
    for seed, pairs in trials.items():
        if len(pairs) < 5:
            continue
        groups = {name: [] for name in names.values()}
        for full, dist, dsa, mixup in pairs:
            groups[names[dsa, mixup]].append((full, dist))
        joint = spearman(*zip(*[(f, d) for f, d, _, _ in pairs]))
        row = dict(n=len(pairs), rho_joint=joint, group_sizes={g: len(p) for g, p in groups.items()})
        weighted, n = 0.0, 0
        for name, group in groups.items():
            row["rho_" + name] = None
            if len(group) >= 5:
                value = spearman(*zip(*group))
                row["rho_" + name] = value
                weighted += len(group) * value
                n += len(group)
        row.update(rho=weighted / n if n else None, n_within=n)
        rows[seed] = {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in row.items()}

    out = dict(n_seeds=len(rows), n_pairs=sum(row["n"] for row in rows.values()), per_seed=rows)
    for key in ("rho", "rho_joint", *("rho_" + g for g in names.values())):
        values = [row[key] for row in rows.values() if row[key] is not None]
        out[key] = float(np.mean(values)) if values else None
        out[key + "_sd"] = float(np.std(values)) if values else None
    return out


def per_seed_mean(pools, k=K, n_classes=None):
    """metrics per trial seed (pools: {trial_seed: (o, d)}), then mean and std (ddof=0) over the seeds."""
    rows = {t: metrics(o, d, k, n_classes) for t, (o, d) in pools.items() if len(o) >= 3}
    keys = ["rho", "ndcg", "overlap", "mrr"] + (["rho_v"] if n_classes else [])
    out = {c: float(np.nanmean([r[c] for r in rows.values()])) for c in keys}
    out.update({c + "_sd": float(np.nanstd([r[c] for r in rows.values()])) for c in keys})
    out.update(n_seeds=len(rows), n_pairs=int(sum(r["n"] for r in rows.values())), per_seed=rows)
    return out
