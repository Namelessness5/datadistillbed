"""按超参数种子和试验种子配对，比较训练结果和参考 CSV 中的 ref_acc。"""
import argparse
import csv
import glob
import json
import math
import os
import sys

CELLS = [
    ("CIFAR-10  / ConvNet",  "cifar10",         "hparams_cifar10.csv",         0.15),
    ("CIFAR-100 / ConvNet",  "cifar100",        "hparams_cifar100.csv",        0.02),
    ("CIFAR-10  / ResNet18", "cifar10-resnet",  "hparams_cifar10_resnet.csv",  0.15),
    ("CIFAR-100 / ResNet18", "cifar100-resnet", "hparams_cifar100_resnet.csv", 0.02),
    ("Tiny-IN   / ConvNet",  "tiny-convnet",    "hparams_tiny_convnet.csv",    0.01),
    ("Tiny-IN   / ResNet18", "tiny-resnet",     "hparams_tiny_resnet.csv",     0.01),
    ("ImageNet  / ResNet18", "imagenet-resnet", "hparams_imagenet_resnet.csv", 0.01),
    # ImageNette ConvNet 使用 compare_two_runs.py 比较两个输出目录。
    ("ImageNette/ ResNet18", "imagenette-resnet",  "hparams_imagenette_resnet.csv",  0.15),
]


def last_run(recs):
    """读取 results.jsonl 中最后一段连续的训练记录。"""
    cut = 0
    for i in range(len(recs) - 1, 0, -1):
        if recs[i].get('epoch', 0) < recs[i - 1].get('epoch', 0):
            cut = i
            break
    return recs[cut:]


def load_new(root, cell):
    """从支持的输出目录结构中读取训练结果。"""
    base = os.path.join(root, 'origin-dmb-' + cell)
    for pat in ('output/origin/*/*/results.jsonl', 'output/*/*/results.jsonl',
                'data/output/*/results.jsonl', '*/results.jsonl'):
        fs = glob.glob(os.path.join(base, pat))
        if fs:
            break
    out, incomplete = {}, 0
    for f in fs:
        try:
            recs = [json.loads(l) for l in open(f, encoding='utf-8') if l.strip()]
        except Exception:
            continue
        if not recs:
            continue
        r = last_run(recs)[-1]
        a = r.get('args', {})
        if float(r.get('epoch', 0)) < float(a.get('epochs', 100)) - 1.5:
            incomplete += 1
            continue
        out[(int(a['hparams_seed']), int(a['trial_seed']))] = float(r.get('env1_in_acc', 0))
    return out, len(fs), incomplete


def load_ref(path):
    out, hp = {}, {}
    with open(path, encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['complete'] != '1':
                continue
            k = (int(row['hparams_seed']), int(row['trial_seed']))
            out[k] = float(row['ref_acc'])
            hp[k] = row
    return out, hp


# 按配置键排序，使分数相同时的顺序一致。
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.abspath(_ROOT))
from domainbed.analysis import metrics as _M   # noqa: E402


def spearman(x, y):
    return _M.spearman(x, y)


def _ordered(keys, A, B):
    ks = sorted(keys)
    return [A[k] for k in ks], [B[k] for k in ks]


def topk_overlap(keys, A, B, k=10):
    a, b = _ordered(keys, A, B)
    return _M.overlap_at_k(a, b, k)


def ndcg(keys, A, B, k=10):
    a, b = _ordered(keys, A, B)
    return _M.ndcg_at_k(a, b, k)


def mrr(keys, A, B, k=10):
    a, b = _ordered(keys, A, B)
    return _M.mrr_at_k(a, b, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--new_root', required=True,
                    help='含 origin-dmb-<cell> 子目录的输出根目录')
    ap.add_argument('--ref_dir', default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'reference'))
    ap.add_argument('--csv', default=None, help='把逐 run 的对比写到这个 csv')
    args = ap.parse_args()

    print("按配置配对的排序一致性")
    print("  参考目录 = %s" % args.ref_dir)
    print("  输出目录 = %s" % args.new_root)
    print()
    print("%-22s %6s %6s %7s %9s %9s %8s %8s %8s %9s %9s %9s" % (
        "cell", "ref", "new", "paired", "rho", "rho_filt",
        "NDCG@10", "Ov@10", "MRR@10", "maxRef", "maxNew", "MAE"))
    print("-" * 130)

    detail = []
    for label, cell, ref_csv, thr in CELLS:
        rpath = os.path.join(args.ref_dir, ref_csv)
        if not os.path.exists(rpath):
            print("%-22s  缺参考文件 %s" % (label, rpath))
            continue
        REF, HP = load_ref(rpath)
        NEW, nfiles, ninc = load_new(args.new_root, cell)
        keys = sorted(set(REF) & set(NEW))
        if len(keys) < 3:
            print("%-22s  配对不足 (ref=%d new=%d 文件=%d 未完成=%d)" % (
                label, len(REF), len(NEW), nfiles, ninc))
            continue

        xs = [REF[k] for k in keys]
        ys = [NEW[k] for k in keys]
        rho = spearman(xs, ys)
        fk = [k for k in keys if REF[k] > thr and NEW[k] > thr]
        rho_f = spearman([REF[k] for k in fk], [NEW[k] for k in fk])
        mae = sum(abs(REF[k] - NEW[k]) for k in keys) / len(keys)

        print("%-22s %6d %6d %7d %9.4f %9.4f %8.4f %8.2f %8.4f %9.4f %9.4f %9.4f" % (
            label, len(REF), len(NEW), len(keys), rho, rho_f,
            ndcg(keys, REF, NEW), topk_overlap(keys, REF, NEW), mrr(keys, REF, NEW),
            max(xs), max(ys), mae))

        for k in keys:
            row = HP[k]
            detail.append({
                'cell': cell, 'hparams_seed': k[0], 'trial_seed': k[1],
                'ref_acc': REF[k], 'new_acc': NEW[k],
                'delta': round(NEW[k] - REF[k], 6),
                'optim': row.get('optim'), 'lr': row.get('lr'),
                'scheduler': row.get('scheduler'),
                'augment_type': row.get('augment_type'),
                'mix_type': row.get('mix_type'),
                'use_label_smoothing': row.get('use_label_smoothing'),
            })

    print()
    print("rho_filt 只统计两组准确率均超过对应阈值的配置。")

    if args.csv and detail:
        with open(args.csv, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
            w.writeheader()
            w.writerows(detail)
        print("\n逐 run 明细 -> %s (%d 行)" % (args.csv, len(detail)))


if __name__ == '__main__':
    main()
