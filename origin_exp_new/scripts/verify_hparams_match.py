"""按种子采样超参数，与参考 CSV 中的数值和类别字段逐项比较。"""
from config_profiles import load_profile
import argparse
import csv
import os
import sys

CELLS = [
    ("cifar10",         "CIFAR10",  "ERM", "origin_cifar10.json",
     "hparams_cifar10.csv"),
    ("cifar100",        "CIFAR100", "ERM", "origin_cifar100.json",
     "hparams_cifar100.csv"),
    ("cifar10-resnet",  "CIFAR10",  "ERM", "origin_cifar10_resnet.json",
     "hparams_cifar10_resnet.csv"),
    ("cifar100-resnet", "CIFAR100", "ERM", "origin_cifar100_resnet.json",
     "hparams_cifar100_resnet.csv"),
    ("tiny-convnet",    "TinyImageNet200", "ERM", "origin_tiny_convnet.json",
     "hparams_tiny_convnet.csv"),
    ("tiny-resnet",     "TinyImageNet200", "ERM", "origin_tiny_resnet.json",
     "hparams_tiny_resnet.csv"),
    # ImageNet 仅检查采样配置，跳过 hparams_seed=0 的默认配置。
    ("imagenet-resnet", "ImageNet", "ERM", "origin_imagenet.json",
     "hparams_imagenet_resnet.csv"),
    ("imagenette-resnet",  "ImageNette", "ERM", "origin_imagenette_resnet.json",
     "hparams_imagenette_resnet.csv"),
]

SKIP_HS0 = {"imagenet-resnet"}

# 跳过依赖本地环境的路径字段。
CHECK = ['model', 'knowledge_distillation', 'KD_temperature', 'optim', 'lr',
         'batch_size', 'scheduler', 'augment_type', 'mix_type',
         'use_label_smoothing', 'label_smoothing', 'use_warm_up',
         'lr_warmup_epochs', 'lr_warmup_method', 'warm_up_ratio',
         'use_weight_decay', 'weight_decay', 'no_bias_decay', 'use_amp']


def norm(v):
    """统一字段格式，将 CSV 空字符串视为 None。"""
    s = str(v)
    if s in ('None', ''):
        return 'None'
    if s in ('True', 'False'):
        return s
    try:
        return '%.10g' % float(s)
    except (TypeError, ValueError):
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref_dir', required=True)
    ap.add_argument('--repo', default='.', help='代码根目录，默认当前目录')
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.repo))
    if os.environ.get('LR_SCHEME', 'old') != 'old':
        print("LR_SCHEME=%s，请将其设为 old 或取消设置。"
              % os.environ['LR_SCHEME'])
        return 1
    try:
        from domainbed import hparams_registry
        from domainbed.lib import misc
    except ImportError as e:
        print("!! 导入失败，检查 --repo 和 PYTHONPATH: %s" % e)
        return 1

    import json
    total_bad = 0
    for cell, dataset, algo, cfg, ref_csv in CELLS:
        path = os.path.join(a.ref_dir, ref_csv)
        if not os.path.exists(path):
            print("%-16s 缺参考文件 %s" % (cell, path))
            total_bad += 1
            continue
        overrides = load_profile(cfg)

        bad = checked = 0
        first_bad = None
        with open(path, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                hs, ts = int(row['hparams_seed']), int(row['trial_seed'])
                if hs == 0 and cell in SKIP_HS0:
                    continue
                if hs == 0:
                    hp = hparams_registry.default_hparams(algo, dataset)
                else:
                    hp = hparams_registry.random_hparams(
                        algo, dataset, misc.seed_hash(hs, ts))
                hp.update(overrides)
                diff = [k for k in CHECK
                        if k in hp and norm(hp[k]) != norm(row.get(k))]
                checked += 1
                if diff:
                    bad += 1
                    if first_bad is None:
                        first_bad = (hs, ts, [(k, hp[k], row.get(k)) for k in diff[:4]])
        total_bad += bad
        mark = "OK" if bad == 0 else "!! 不匹配"
        print("%-16s 检查 %3d 个 seed，不一致 %3d 个   %s" % (cell, checked, bad, mark))
        if first_bad:
            hs, ts, ds = first_bad
            print("     首个不一致 (hparams_seed=%d, trial_seed=%d):" % (hs, ts))
            for k, mine, ref in ds:
                print("        %-22s 采样值=%s  参考=%s" % (k, mine, ref))

    print()
    if total_bad == 0:
        print("已检查的超参数与参考数据一致。")
        return 0
    print("有 %d 项检查未通过。" % total_bad)
    print("请核对参考文件、采样配置和依赖版本。")
    return 1


if __name__ == '__main__':
    sys.exit(main())
