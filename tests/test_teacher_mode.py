"""Check teacher evaluation mode and BatchNorm buffers across checkpoints.

Requires a CIFAR-10 test set and an SRe2L CIFAR-10 teacher.
"""
import json
import os
import subprocess
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.dirname(HERE)
sys.path.insert(0, RELEASE); sys.path.insert(0, HERE)
DATA_ROOT = os.environ.get("DD_DATA_ROOT")
TEACHER = os.environ.get("DD_TEST_TEACHER")


def main():
    missing = [n for n, v in (("DD_DATA_ROOT", DATA_ROOT), ("DD_TEST_TEACHER", TEACHER)) if not v]
    if missing:
        raise SystemExit("set " + ", ".join(missing))
    from test_regression_v2 import make_ipc1_folder
    from domainbed import algorithms, config, datasets, teachers
    from domainbed.lib import misc
    tmp = tempfile.mkdtemp(prefix="dd_teacher_")
    data = make_ipc1_folder(os.path.join(tmp, "cifar10_ipc1"))
    cell = dict(model="resnet", model_name="low_res_resnet18", knowledge_distillation=True, teacher_model_path=TEACHER)
    # in-process: the fingerprint survives train(), accuracy evaluation and updates
    os.environ["DD_DATA_ROOT"] = DATA_ROOT
    hp, _ = config.resolve("CIFAR10", 7, 0, json.dumps(cell), 2)
    ds = datasets.CIFAR10(data, [1], hp)
    alg = algorithms.ERM(ds.input_shape, 10, 1, hp)
    fp0 = teachers.bn_fingerprint(alg.tmodel)
    alg.train(); assert not alg.tmodel.training
    from torch.utils.data import DataLoader, Subset
    x, y = next(iter(DataLoader(ds[0], batch_size=10)))
    alg.update(x.float(), y.long())
    misc.accuracy(alg, DataLoader(Subset(ds[1], range(64)), batch_size=32), None, "cpu")
    alg.update(x.float(), y.long())
    assert not alg.tmodel.training and teachers.bn_fingerprint(alg.tmodel) == fp0 and alg.check_teacher() == fp0
    # the same checks through a real run with two checkpoints
    cp = os.path.join(tmp, "cell.json"); json.dump(cell, open(cp, "w")); out = os.path.join(tmp, "run")
    cmd = [sys.executable, "-m", "domainbed.scripts.train", "--dataset", "CIFAR10", "--data_dir", data, "--hparams", cp, "--hparams_seed", "7",
           "--trial_seed", "0", "--seed", "1", "--epochs", "2", "--checkpoints", "2", "--output_dir", out, "--train_workers", "0", "--eval_workers", "4"]
    r = subprocess.run(cmd, cwd=RELEASE, env=dict(os.environ, OMP_NUM_THREADS="8"), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    lines = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
    assert len(lines) == 2 and all(l["teacher_bn_fingerprint_ok"] for l in lines)
    prov = json.load(open(os.path.join(out, "provenance.json")))
    assert prov["teacher_test_acc_start"] == prov["teacher_test_acc_end"] > 0.9 and prov["teacher_bn_fingerprint"] == fp0
    print(f"  ok: teacher {prov['teacher_arch']} stays in eval mode with unchanged BatchNorm buffers across updates and evaluations; "
          f"test accuracy {prov['teacher_test_acc_start']:.4f} at start and end")
    # a teacher at chance is refused
    bad = dict(cell, teacher_model_path=os.path.join(tmp, "random.pth"))
    torch.save({"state_dict": {k: v for k, v in alg.tmodel.state_dict().items()}}, bad["teacher_model_path"])
    sd = torch.load(bad["teacher_model_path"], weights_only=True); sd["state_dict"]["fc.weight"].zero_(); torch.save(sd, bad["teacher_model_path"])
    json.dump(bad, open(cp, "w"))
    r = subprocess.run(cmd, cwd=RELEASE, env=dict(os.environ, OMP_NUM_THREADS="8"), capture_output=True, text=True)
    assert r.returncode != 0 and "chance accuracy" in (r.stdout + r.stderr), "a teacher at chance must be refused"
    print("  ok: a wrong (chance-level) teacher is refused at start-up")
    print("OK")


if __name__ == "__main__":
    main()
