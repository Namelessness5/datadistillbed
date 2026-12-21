"""Check Tiny-ImageNet distillation with 224 px teacher and 64 px student views.

Supply --e5-dir, --train and --val. DD_BENCH_ROOT resolves teacher paths.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.dirname(HERE)
sys.path.insert(0, RELEASE)
from domainbed import config, hparams_registry, teachers   # noqa: E402
from domainbed.lib import misc                              # noqa: E402

E5_KEYS = dict(teacher_stem="wmdd_official", teacher_chunk=512, teacher_amp=True, train_view_size=224, student_input_size=64,
               knowledge_distillation=True, model="resnet", model_name="low_res_resnet18")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e5-dir", default=os.environ.get("DD_E5_HPARAMS"))
    ap.add_argument("--train", default=os.environ.get("DD_E5_TRAIN")); ap.add_argument("--val", default=os.environ.get("DD_E5_VAL"))
    ap.add_argument("--n", type=int, default=5); ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    missing = [n for n, v in (("DD_E5_HPARAMS or --e5-dir", a.e5_dir), ("DD_E5_TRAIN or --train", a.train), ("DD_E5_VAL or --val", a.val),
                              ("DD_BENCH_ROOT", os.environ.get("DD_BENCH_ROOT"))) if not v]
    if missing:
        raise SystemExit("set " + ", ".join(missing))
    files = sorted(glob.glob(os.path.join(a.e5_dir, "WMDD_tiny_e5_h*_t0.json")))
    assert len(files) == 100, f"{len(files)} WMDD configurations found, expected 100"
    overrides = 0
    for f in files:
        h = int(os.path.basename(f).split("_h")[1][:3])
        hp, info = config.resolve("TinyImageNet200", h, 0, f, 300)
        for k, v in E5_KEYS.items():
            assert hp[k] == v, (f, k, hp[k])
        assert hp["label_protocol"] == "kd" and hp["teacher_input_size"] == 0 and hp["input_size"] == 64
        assert "teacher_frozen_eval" in info["ignored_keys"] and not info["overridden"]
        overrides += bool(info["overridden"])
    print(f"  ok: WMDD configurations use dual views without hyperparameter overrides")
    # chunked teacher forward equals the unchunked one for an eval-mode teacher
    hp, _ = config.resolve("TinyImageNet200", 0, 0, files[0], 300)
    tm, arch = teachers.load_teacher(hp, 200, "cpu")
    assert arch == "wmdd_resnet18_tiny" and tm.conv1.stride == (2, 2) and tm.conv1.padding == (3, 3)
    x = torch.randn(7, 3, 224, 224)
    z1 = teachers.teacher_forward(tm, x, dict(hp, teacher_chunk=3)); z2 = teachers.teacher_forward(tm, x, dict(hp, teacher_chunk=0))
    assert torch.allclose(z1, z2, atol=1e-5); print("  ok: WMDD official stem on the teacher; chunked forward equals the whole-batch forward")
    if not (a.train and a.val):
        print("no --train/--val folders: the short runs are skipped"); print("OK"); return
    tmp = tempfile.mkdtemp(prefix="dd_e5_")
    for f in files[:a.n]:
        h = int(os.path.basename(f).split("_h")[1][:3]); out = os.path.join(tmp, f"h{h:03d}")
        cmd = [sys.executable, "-m", "domainbed.scripts.train", "--dataset", "TinyImageNet200", "--data_dir", a.train, "--test_dir", a.val,
               "--hparams", f, "--hparams_seed", str(h), "--trial_seed", "0", "--seed", str(misc.seed_hash("TinyImageNet200", "ERM", [1], h, 0)),
               "--epochs", str(a.epochs), "--checkpoints", "2", "--output_dir", out, "--train_workers", "4", "--eval_workers", "4", "--skip_train_eval"]
        r = subprocess.run(cmd, cwd=RELEASE, env=dict(os.environ, OMP_NUM_THREADS="16"), capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2500:]
        log = open(os.path.join(out, "out.txt")).read()
        prov = json.load(open(os.path.join(out, "provenance.json")))
        lines = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
        assert "teacher: wmdd_resnet18_tiny" in log and "stem wmdd_official" in log
        assert all(l["teacher_bn_fingerprint_ok"] for l in lines) and prov["teacher_test_acc_end"] == prov["teacher_test_acc_start"]
        print(f"  ok: h{h:03d}: {len(lines)} checkpoints, teacher test accuracy {prov['teacher_test_acc_start']:.3f}, student acc {lines[-1]['env1_in_acc']:.3f}, "
              f"views {prov['n_train']} train / {prov['n_test']} test images")
    print("OK")


if __name__ == "__main__":
    main()
