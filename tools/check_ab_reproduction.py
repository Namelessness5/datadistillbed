"""Compare final test accuracies in two run trees by dataset and seed pair.

Exit with an error if no runs match or any absolute difference exceeds
--tolerance in percentage points.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from domainbed.analysis import records as R   # noqa: E402


def index(root):
    out = {}
    for r in R.from_directory_tree(root):
        if r.get("key") is None or r["status"] not in R.COUNTED:
            continue
        out[(r["dataset"], r["key"])] = r
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reference", required=True); ap.add_argument("--new", required=True)
    ap.add_argument("--tolerance", type=float, default=3.0)
    a = ap.parse_args()
    ref, new = index(a.reference), index(a.new)
    keys = sorted(set(ref) & set(new))
    if not keys:
        raise SystemExit("no matching runs")
    d = np.array([100 * (new[k]["final_acc"] - ref[k]["final_acc"]) for k in keys])
    for k, x in zip(keys, d):
        print(f"{k[0]} h{k[1][0]:03d}_t{k[1][1]}: reference {100 * ref[k]['final_acc']:.2f}  new {100 * new[k]['final_acc']:.2f}  diff {x:+.2f}")
    bad = int((np.abs(d) > a.tolerance).sum())
    print(f"{len(keys)} pairs: mean difference {d.mean():+.2f} points, mean absolute {np.abs(d).mean():.2f}, max absolute {np.abs(d).max():.2f}, "
          f"{bad} beyond {a.tolerance} points")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
