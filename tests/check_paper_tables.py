"""Compare paired metrics from a raw-results directory with a reference table.

    python tests/check_paper_tables.py <raw-results dir> <consistency_tables.json>

The output includes pair counts and excluded records for each comparison.
"""
import json
import sys

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from domainbed.analysis import records as R
from domainbed.analysis.pairing import cell_consistency


def main(raw, tables):
    T = json.load(open(tables))["cells"]
    checks = [("CIFAR10/convnet/DC", "trick", "cifar10_DCe350_ipc50_convnet_", "origin-dmb-cifar10"),
              ("CIFAR10/convnet/MTT", "trick", "cifar10_MTTe350_ipc50_convnet_", "origin-dmb-cifar10"),
              ("CIFAR100/convnet/NCFM", "trick", "cifar100_NCFMe350_ipc50_convnet_", "origin-dmb-cifar100"),
              ("CIFAR10/resnet/CVDD", "trick", "cifar10_CVDDe350_ipc50_resnet_", "origin-dmb-cifar10-resnet"),
              ("CIFAR100/resnet/SRe2L", "trick", "cifar100_SRe2Le350_ipc50_resnet_", "origin-dmb-cifar100-resnet")]
    worst = 0.0
    for key, fam, dcell, fcell in checks:
        dist = R.from_parquet(raw, [fam], [dcell]); full = R.from_parquet(raw, [fam], [fcell])
        c = cell_consistency(dist, full, 10)
        p = T[key]
        diffs = {m: abs(c[m] - p[m]) for m in ("rho", "ndcg", "overlap", "mrr")}
        diffs["rho_v"] = abs(c["rho_v"] - p["rho_viable"])
        worst = max(worst, max(diffs.values()))
        print(f"{key}: module rho {c['rho']:.4f} ndcg {c['ndcg']:.4f} overlap {c['overlap']:.3f} mrr {c['mrr']:.4f} rho_v {c['rho_v']:.4f} | reference "
              f"{p['rho']:.4f} {p['ndcg']:.4f} {p['overlap']:.3f} {p['mrr']:.4f} {p['rho_viable']:.4f} | pairs {c['n_pairs']} vs {p['n_pairs']}; "
              f"distilled {c['distilled_counts']} full {c['full_counts']} dropped {c['dropped_pairs']}")
    print("largest absolute difference:", round(worst, 5))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
