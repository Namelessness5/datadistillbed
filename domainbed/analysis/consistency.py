"""Compare distilled and full-data runs matched by configuration.

    python -m domainbed.analysis.consistency --distilled <sweep dir> --full <sweep dir> [--k 10] [--json out.json]
    python -m domainbed.analysis.consistency --parquet <run tables dir> --distilled-cell <cell> --full-cell <cell> \
        [--families f1,f2] [--k 10]

Runs are read with the inclusion policy of domainbed.analysis.records; the distilled runs are grouped by label
protocol (and NATS recipe) and every group is reported against the same hard-label full-data runs.
"""
import argparse
import json

from domainbed.analysis import records as R
from domainbed.analysis.pairing import cell_consistency, group_by_protocol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distilled", help="directory tree of the distilled runs")
    ap.add_argument("--full", help="directory tree of the full-data runs")
    ap.add_argument("--parquet", help="optional local directory of run tables in Parquet format")
    ap.add_argument("--distilled-cell"); ap.add_argument("--full-cell"); ap.add_argument("--families", default=None)
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.parquet:
        fams = a.families.split(",") if a.families else None
        dist = R.from_parquet(a.parquet, fams, [a.distilled_cell])
        full = R.from_parquet(a.parquet, fams, [a.full_cell])
    else:
        dist, full = R.from_directory_tree(a.distilled), R.from_directory_tree(a.full)
    full = [r for r in full if r.get("key") is not None]
    out = {}
    for (proto, recipe), recs in sorted(group_by_protocol([r for r in dist if r.get("key") is not None]).items(), key=str):
        name = proto + (f"/{recipe}" if recipe else "")
        out[name] = cell_consistency(recs, full, a.k)
        c = out[name]
        if "rho_joint" in c:
            scores = "  ".join(f"{key} {c[key]:.3f}" if c[key] is not None else f"{key} n/a"
                               for key in ("rho", "rho_joint", "rho_plain", "rho_dsa"))
            print(f"{name}: {c['n_pairs']} pairs over {c['n_seeds']} seeds: {scores}  dropped pairs {c['dropped_pairs']}")
            continue
        print(f"{name}: {c.get('n_pairs', 0)} pairs over {c.get('n_seeds', 0)} seeds: rho {c.get('rho', float('nan')):.3f}  "
              f"NDCG@{a.k} {c.get('ndcg', float('nan')):.3f}  Overlap@{a.k} {c.get('overlap', float('nan')):.2f}  MRR@{a.k} {c.get('mrr', float('nan')):.3f}"
              + (f"  rho_v {c['rho_v']:.3f}" if 'rho_v' in c else "")
              + f"   distilled {c['distilled_counts']}  full {c['full_counts']}  dropped pairs {c['dropped_pairs']}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
