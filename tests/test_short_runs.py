"""Check short schedules, final-step evaluation, test splits and early stopping."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.dirname(HERE)
DATA_ROOT = os.environ.get("DD_DATA_ROOT")


def main():
    if not DATA_ROOT:
        raise SystemExit("set DD_DATA_ROOT (the real datasets: cifar10/)")
    sys.path.insert(0, HERE)
    from test_regression_v2 import make_ipc1_folder
    tmp = tempfile.mkdtemp(prefix="dd_short_")
    data = make_ipc1_folder(os.path.join(tmp, "cifar10_ipc1"))
    for epochs, policy, warm in [(1, "steplr", True), (2, "steplr", False), (2, "ncfm_steplr", True), (1, "cosineannealinglr", True),
                                 (50, "steplr", True), (3, "polynomiallr", False), (2, "linearlr", True), (2, "dm_steplr", False)]:
        cell = dict(model="convnet", model_name="convnet", scheduler=policy, use_warm_up=warm, batch_size=128, augment_type="none", mix_type=None)
        cp = os.path.join(tmp, f"cell_{epochs}_{policy}.json"); json.dump(cell, open(cp, "w"))
        out = os.path.join(tmp, f"run_{epochs}_{policy}_{warm}")
        cmd = [sys.executable, "-m", "domainbed.scripts.train", "--dataset", "CIFAR10", "--data_dir", data, "--hparams", cp,
               "--hparams_seed", "2", "--trial_seed", "0", "--seed", "1", "--epochs", str(epochs), "--checkpoints", "100",
               "--output_dir", out, "--train_workers", "0", "--eval_workers", "0", "--allow_override", "--skip_train_eval"]
        env = dict(os.environ, DD_DATA_ROOT=DATA_ROOT, OMP_NUM_THREADS="8")
        r = subprocess.run(cmd, cwd=RELEASE, env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"{epochs} epochs {policy}: {r.stderr[-2000:]}"
        lines = [json.loads(l) for l in open(os.path.join(out, "results.jsonl"))]
        assert lines[-1]["step"] == epochs and abs(lines[-1]["epoch"] - epochs) < 1e-9, "the last step must be evaluated"
        assert os.path.exists(os.path.join(out, "done")) and os.path.exists(os.path.join(out, "provenance.json"))
        assert all(np.isfinite(l["lr"]) and l["lr"] > 0 for l in lines)
        print(f"  ok: {epochs} epochs, {policy}, warm-up {warm}: {len(lines)} checkpoints, lrs {[round(l['lr'], 6) for l in lines][:4]}")
    # Early stopping must evaluate both halves of the stratified test split.
    out_h = os.path.join(tmp, "run_halves_stop")
    cmd_h = cmd[:cmd.index("--output_dir")] + ["--output_dir", out_h, "--train_workers", "0", "--eval_workers", "0", "--allow_override", "--skip_train_eval",
                                                "--test_halves", "--epochs", "2", "--stop_epoch", "1", "--checkpoints", "2"]
    r = subprocess.run(cmd_h, cwd=RELEASE, env=env, capture_output=True, text=True); assert r.returncode == 0, r.stderr[-2000:]
    lines = [json.loads(l) for l in open(os.path.join(out_h, "results.jsonl"))]
    assert len(lines) == 1 and abs(lines[-1]["epoch"] - 1.0) < 1e-9 and os.path.exists(os.path.join(out_h, "done")), lines
    assert isinstance(lines[-1]["env1_in_acc"], float) and isinstance(lines[-1]["env1_out_acc"], float), "both halves scored"
    assert "validation index sha256" in r.stdout and lines[-1]["args"]["stop_epoch"] == 1
    sys.path.insert(0, RELEASE)
    from domainbed.analysis import records as R
    rec = R.from_run_dir(out_h)   # the planned length is the stop epoch: not an interruption (a 1-epoch run on 10 images sits at chance, so it may count as diverged)
    assert rec["epochs"] == 1 and abs(rec["last_epoch"] - 1.0) < 1e-9 and rec["status"] in ("completed", "diverged"), rec
    print("  ok: --test_halves scores env1_out (validation half) and env1_in (test half); --stop_epoch 1 of 2 ends the run evaluated and complete")
    # an existing results.jsonl is moved aside, never appended to
    r = subprocess.run(cmd, cwd=RELEASE, env=env, capture_output=True, text=True); assert r.returncode == 0
    assert os.path.exists(os.path.join(out, "results.attempt1.jsonl")) and len(open(os.path.join(out, "results.jsonl")).readlines()) == 2
    print("  ok: a second attempt starts a fresh results.jsonl (results.attempt1.jsonl keeps the first)")
    # a step cap that would truncate the run is refused
    r = subprocess.run(cmd + ["--n_steps", "1"], cwd=RELEASE, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "truncate" in (r.stdout + r.stderr); print("  ok: a truncating --n_steps is refused")
    print("OK")


if __name__ == "__main__":
    main()
