"""按 hparams_seed 和 trial_seed 配对，比较两个输出目录的准确率排序。"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_to_reference import load_new, spearman, ndcg, topk_overlap, mrr  # noqa: E402


def split_dir(d):
    d = os.path.abspath(d).rstrip('/\\')
    parent, name = os.path.split(d)
    prefix = 'origin-dmb-'
    if not name.startswith(prefix):
        print("目录名需形如 origin-dmb-<cell>: %s" % d)
        sys.exit(1)
    return parent, name[len(prefix):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir_a', required=True, help='第一遍的输出目录')
    ap.add_argument('--dir_b', required=True, help='第二遍的输出目录')
    ap.add_argument('--thr', type=float, default=0.15, help='可用精度阈值')
    args = ap.parse_args()

    A, nfa, inca = load_new(*split_dir(args.dir_a))
    B, nfb, incb = load_new(*split_dir(args.dir_b))
    keys = sorted(set(A) & set(B))
    if len(keys) < 3:
        print("配对不足: a=%d(未完成%d) b=%d(未完成%d) paired=%d" % (
            len(A), inca, len(B), incb, len(keys)))
        return

    xs = [A[k] for k in keys]
    ys = [B[k] for k in keys]
    rho = spearman(xs, ys)
    fk = [k for k in keys if A[k] > args.thr and B[k] > args.thr]
    rho_f = spearman([A[k] for k in fk], [B[k] for k in fk])
    mae = sum(abs(A[k] - B[k]) for k in keys) / len(keys)

    print("两遍互比  a=%d b=%d paired=%d (未完成 a=%d b=%d)" % (
        len(A), len(B), len(keys), inca, incb))
    print("rho=%.4f  rho_filt=%.4f  NDCG@10=%.4f  Ov@10=%.2f  MRR@10=%.4f" % (
        rho, rho_f, ndcg(keys, A, B), topk_overlap(keys, A, B), mrr(keys, A, B)))
    print("maxA=%.4f  maxB=%.4f  MAE=%.4f" % (max(xs), max(ys), mae))


if __name__ == '__main__':
    main()
