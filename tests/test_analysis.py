"""Test configuration pairing, run inclusion, label protocols and ranking metrics."""
import json
import math
import os
import random
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from domainbed.analysis import metrics as M                         # noqa: E402
from domainbed.analysis import records as R                         # noqa: E402
from domainbed.analysis.pairing import cell_consistency, group_by_protocol, pair   # noqa: E402


def write_run(root, name, hseed, tseed, accs, epochs, kd=False, nan_at=None, loss=1.0, teacher=None, attempts=1):
    d = os.path.join(root, name); os.makedirs(d, exist_ok=True)
    hp = dict(lr=0.01, optim="adamw", batch_size=256, scheduler="constant", augment_type="none", mix_type=None,
              knowledge_distillation=kd, teacher_model_path=teacher, label_protocol="kd" if kd else "hard", use_weight_decay=True)
    args = dict(dataset="CIFAR10", hparams_seed=hseed, trial_seed=tseed, epochs=epochs, seed=hseed * 7 + tseed)
    with open(os.path.join(d, "results.jsonl"), "w") as f:
        for att in range(attempts):
            for i, a in enumerate(accs):
                step = i + 1
                l = float("nan") if (nan_at is not None and i >= nan_at) else loss
                f.write(json.dumps(dict(step=step, epoch=step, env1_in_acc=a, env0_in_acc=a, loss=l, hparams=hp, args=args)) + "\n")
    return d


def main():
    tmp = tempfile.mkdtemp(prefix="dd_analysis_")
    rng = random.Random(0)
    n = 40
    truth = {h: rng.random() for h in range(n)}                       # full-data accuracy of configuration h
    # two sweeps with identical rankings, directories created in shuffled order on each side
    for side, shift in (("full", 0.0), ("dist", -0.3)):
        order = list(range(n)); rng.shuffle(order)
        for j, h in enumerate(order):
            write_run(os.path.join(tmp, side), f"run{j:03d}", h, 0, [0.1, truth[h] + shift], 2)
    full = R.from_directory_tree(os.path.join(tmp, "full")); dist = R.from_directory_tree(os.path.join(tmp, "dist"))
    c = cell_consistency(dist, full)
    assert abs(c["rho"] - 1.0) < 1e-12 and c["ndcg"] == 1.0 and c["overlap"] == 1.0, c
    assert abs(c["mrr"] - sum(1 / i for i in range(1, 11)) / 10) < 1e-12, "MRR of a perfect top 10 is H_10 / 10"
    print("  ok: identical rankings under shuffled directory creation give rho 1.0, NDCG 1, Overlap 1, MRR H_10/10")

    # inclusion policy: one run of each category
    root = os.path.join(tmp, "policy")
    write_run(root, "completed", 1, 0, [0.5, 0.6], 2)
    write_run(root, "diverged_nan", 2, 0, [0.5, 0.1], 2, nan_at=1)
    write_run(root, "diverged_chance", 3, 0, [0.1, 0.1], 2)
    write_run(root, "infrastructure", 4, 0, [0.5], 2)                 # stopped before the last epoch, not at chance
    write_run(root, "timeout", 5, 0, [0.5], 2)
    write_run(root, "interrupted_at_chance", 6, 0, [0.1], 2)          # stopped early at chance with a finite loss: an interruption, not a divergence
    os.makedirs(os.path.join(root, "missing"))
    recs = R.from_directory_tree(root)
    by = {os.path.basename(r["source"]): r["status"] for r in recs}
    assert by == {"completed": "completed", "diverged_nan": "diverged", "diverged_chance": "diverged", "infrastructure": "infrastructure",
                  "timeout": "infrastructure", "interrupted_at_chance": "infrastructure"}, by
    assert R.from_run_dir(os.path.join(root, "timeout"), timed_out=True)["status"] == "timeout"
    assert R.from_run_dir(os.path.join(root, "interrupted_at_chance"), timed_out=True)["status"] == "timeout"
    assert R.from_run_dir(os.path.join(root, "missing"))["status"] == "missing"
    cnt = R.counts(recs); assert cnt["completed"] == 1 and cnt["diverged"] == 2 and cnt["infrastructure"] == 3, cnt
    # precedence of the classifier: a NaN loss first; an interrupted run is an infrastructure failure or a timeout whatever
    # its accuracy was (the trainer stops early only on NaN); chance accuracy counts as a divergence at completion only
    assert R.classify(0.1, 7, 350, [1.0], 10) == "infrastructure" and R.classify(0.1, 7, 350, [1.0], 10, timed_out=True) == "timeout"
    assert R.classify(0.1, 7, 350, [float("nan")], 10, timed_out=True) == "diverged" and R.classify(0.5, 7, 350, [1.0], 10, stopped_by_nan=True) == "diverged"
    assert R.classify(0.1, 350, 350, [1.0], 10) == "diverged" and R.classify(0.5, 350, 350, [1.0], 10) == "completed"
    print("  ok: inclusion policy classifies completed / diverged (NaN, chance at completion) / infrastructure / timeout / missing:", cnt)
    # diverged runs count at their recorded accuracy; infrastructure failures are not paired
    write_run(os.path.join(tmp, "pfull"), "a", 1, 0, [0.5, 0.9], 2); write_run(os.path.join(tmp, "pfull"), "b", 2, 0, [0.5, 0.7], 2)
    write_run(os.path.join(tmp, "pfull"), "c", 3, 0, [0.5, 0.8], 2); write_run(os.path.join(tmp, "pfull"), "d", 4, 0, [0.5, 0.6], 2)
    write_run(os.path.join(tmp, "pdist"), "a", 1, 0, [0.5, 0.4], 2); write_run(os.path.join(tmp, "pdist"), "b", 2, 0, [0.5, 0.1], 2, nan_at=1)
    write_run(os.path.join(tmp, "pdist"), "c", 3, 0, [0.5, 0.3], 2); write_run(os.path.join(tmp, "pdist"), "d", 4, 0, [0.5], 2)
    pools = pair(R.from_directory_tree(os.path.join(tmp, "pdist")), R.from_directory_tree(os.path.join(tmp, "pfull")))
    assert pools[0] == ([0.9, 0.7, 0.8], [0.4, 0.1, 0.3]) and pair.last_dropped == {"infrastructure/completed": 1}, (pools, pair.last_dropped)
    print("  ok: the diverged run counts at 0.1, the infrastructure failure drops its pair")

    # the parquet reader applies the same planned length as the directory reader: a run with a stop_epoch argument is complete at its stop
    try:
        import pyarrow as pa, pyarrow.parquet as pq
    except ImportError:
        pa = None
    if pa is not None:
        def prow(h, last, stop):
            a = dict(dataset="CIFAR100", epochs=100, hparams_seed=h, trial_seed=10, seed=h, stop_epoch=stop)
            return dict(family="f", cell="c", dataset="CIFAR100", method="origin", model="resnet", ipc=1, epochs_budget=100, hparams_seed=h, trial_seed=10, seed=h,
                        content_id=f"r:{h}", attempt_index=0, n_attempts=1, final_acc=0.5, last_epoch=float(last), complete=True, hparams_json=json.dumps(dict(lr=0.1)),
                        args_json=json.dumps(a), loss=[1.0] * 3, source_path=f"runs/x/{h}/results.jsonl")
        pdir = os.path.join(tmp, "pq", "data", "runs"); os.makedirs(pdir)
        pq.write_table(pa.Table.from_pylist([prow(1, 20, 20), prow(2, 20, None), prow(3, 100, None)]), os.path.join(pdir, "f-000.parquet"))
        pr = {r["key"][0]: r for r in R.from_parquet(os.path.join(tmp, "pq"))}
        assert (pr[1]["status"], pr[1]["epochs"]) == ("completed", 20) and pr[2]["status"] == "infrastructure" and (pr[3]["status"], pr[3]["epochs"]) == ("completed", 100), {h: (r["status"], r["epochs"]) for h, r in pr.items()}
        print("  ok: the parquet reader takes a stop_epoch run as complete at its stop (20), an unplanned stop at 20 of a 100-epoch run as an infrastructure failure")
    else:
        print("  (pyarrow not importable: the parquet reader's stop_epoch rule is not checked)")

    # attempts: the last attempt is the run
    d = write_run(os.path.join(tmp, "att"), "x", 9, 0, [0.2, 0.3], 2, attempts=2)
    r = R.from_run_dir(d); assert r["n_attempts"] == 2 and r["final_acc"] == 0.3
    # the stored legacy key is dropped from the record's configuration
    assert "use_weight_decay" not in r["hparams"]
    print("  ok: last attempt of an appended results.jsonl; legacy keys dropped from stored configurations")

    # protocol identity: the same configuration under hard and kd survives as two results, each paired with the same full-data run
    fullp = os.path.join(tmp, "idfull"); distp = os.path.join(tmp, "iddist")
    for h in range(12):
        write_run(fullp, f"f{h}", h, 0, [0.3, truth[h]], 2)
        write_run(distp, f"hard{h}", h, 0, [0.3, truth[h] * 0.8], 2)
        write_run(distp, f"kd{h}", h, 0, [0.3, truth[h] * 0.5 + 0.1], 2, kd=True, teacher="t.pth")
    dist = R.from_directory_tree(distp); full = R.from_directory_tree(fullp)
    try:
        pair(dist, full); raise AssertionError("mixed protocols must be refused")
    except ValueError as e:
        print("  ok: pairing refuses a mixed-protocol pool:", str(e)[:60])
    groups = group_by_protocol(dist)
    assert set(groups) == {("hard", None), ("kd", None)} and all(len(g) == 12 for g in groups.values())
    res = {k: cell_consistency(g, full) for k, g in groups.items()}
    assert res[("hard", None)]["n_pairs"] == 12 and res[("kd", None)]["n_pairs"] == 12
    assert abs(res[("hard", None)]["rho"] - 1.0) < 1e-12 and abs(res[("kd", None)]["rho"] - 1.0) < 1e-12
    print("  ok: protocol identity: hard and kd groups of the same keys each pair with the same full-data runs")

    # Check that the reader and trainer map legacy NATS keys consistently.
    legacy = R.clean_hparams(dict(lr=0.1, dsa_augment=False, use_NAS_model=True, use_weight_decay=True, data_augmentation=True))
    assert legacy == dict(lr=0.1, augment_type="PadCropFlip", model="nats"), legacy
    assert R.clean_hparams(dict(dsa_augment=True, use_NAS_model=False)) == dict(augment_type="dsa")
    print("  ok: legacy NATS keys of stored configurations are mapped like the trainer maps them")

    # A trial with unequal group sizes. The second trial has one reversed group.
    # The two trials receive equal weight regardless of their candidate counts.
    trial0 = [(i, i, False, False) for i in range(10)]
    trial0 += [(i, 4 - i, True, False) for i in range(5)]
    trial0 += [(i, i, False, True) for i in range(4)]  # contributes only to joint rho
    trial1 = [(i, 4 - i, True, True) for i in range(5)]
    nas = M.nas_summary({0: trial0, 1: trial1})
    assert abs(nas["per_seed"][0]["rho"] - 1/3) < 1e-12 and abs(nas["rho"] + 1/3) < 1e-12
    assert nas["per_seed"][0]["n_within"] == 15 and nas["n_pairs"] == 24
    assert nas["rho_mixup"] is None and nas["per_seed"][1]["rho_plain"] is None
    assert abs(nas["rho_dsa"] + 1) < 1e-12 and abs(nas["rho_plain"] - 1) < 1e-12
    joint0 = M.spearman([p[0] for p in trial0], [p[1] for p in trial0])
    assert abs(nas["rho_joint"] - (joint0 - 1) / 2) < 1e-12
    assert M.nas_summary({0: trial0[-4:]})["rho"] is None

    # Read paired records using the example on one side and old keys on the other.
    from domainbed import config
    spec = os.path.join(os.path.dirname(HERE), "tools", "configs", "nats", "example.json")
    for h in range(30):
        hp, _ = config.resolve("CIFAR10", h, 0, spec, 2)
        old = dict(use_NAS_model=True, NAS_seed=hp["NAS_seed"], data_augmentation=True,
                   dsa_augment=hp["augment_type"] == "dsa", mix_type=hp["mix_type"])
        for side, conf in (("new", hp), ("old", old)):
            path = os.path.join(tmp, side, str(h))
            os.makedirs(path)
            with open(os.path.join(path, "results.jsonl"), "w") as f:
                f.write(json.dumps(dict(step=2, epoch=2, env1_in_acc=truth[h], loss=1.0, hparams=conf,
                                        args=dict(dataset="CIFAR10", hparams_seed=h, trial_seed=0, epochs=2, seed=h))) + "\n")
    new = R.from_directory_tree(os.path.join(tmp, "new"))
    old = R.from_directory_tree(os.path.join(tmp, "old"))
    res = cell_consistency(new, old)
    assert res["n_pairs"] == 30 and abs(res["rho"] - 1) < 1e-12 and abs(res["rho_joint"] - 1) < 1e-12
    for field, replacement in [("dataset", "CIFAR100"), ("seed", 999), ("NAS_seed", -1),
                               ("mix_type", "cutmix"), ("augment_type", "none")]:
        bad = dict(new[0], hparams=dict(new[0]["hparams"]))
        if field in ("dataset", "seed"):
            bad[field] = replacement
        else:
            bad["hparams"][field] = replacement
        try:
            cell_consistency([bad] + new[1:], old)
            raise AssertionError(f"must reject mismatched {field}")
        except ValueError:
            pass
    from tools.check_archived_vectors import compare
    archived = {(1, 0): dict(seed=None, hp=dict(use_NAS_model=True, NAS_seed=4432,
                                             dsa_augment=False, mix_type=None))}
    assert not compare("CIFAR10", spec, 2, archived, set(), False)
    archived[1, 0]["hp"].update(NAS_seed=4433, dsa_augment=True)
    differences = compare("CIFAR10", spec, 2, archived, set(), False)
    assert set(differences[0][1]) == {"NAS_seed", "augment_type"}
    assert R.classify(0.9, 1.75, 2, [1.0], 10) == "infrastructure"
    assert M.overlap_at_k([3, 2, 1], [1, 2, 3]) == 1
    print("  ok: joint and stratified NAS, pairing guards and small groups")

    # metric definitions on a hand-made example (k = 3)
    o = [0.9, 0.8, 0.7, 0.6, 0.5]; d = [0.5, 0.9, 0.6, 0.8, 0.7]   # distilled ranks: cfg1, cfg3, cfg4, cfg2, cfg0
    disc = [1 / math.log2(i + 1) for i in (1, 2, 3)]
    ndcg = (0.8 * disc[0] + 0.6 * disc[1] + 0.5 * disc[2]) / (0.9 * disc[0] + 0.8 * disc[1] + 0.7 * disc[2])
    assert abs(M.ndcg_at_k(o, d, 3) - ndcg) < 1e-12
    assert M.overlap_at_k(o, d, 3) == 1 / 3                         # distilled top 3 = {1, 3, 4}; true top 3 = {0, 1, 2}
    assert abs(M.mrr_at_k(o, d, 3) - (1 / 2 + 1 / 4 + 1 / 5) / 3) < 1e-12, "MRR is the mean of 1/r_i"
    ch = M.chance(o, 3); assert abs(ch["overlap"] - 3 / 5) < 1e-12 and abs(ch["mrr"] - (1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 5) / 5) < 1e-12
    assert abs(M.spearman(o, d) - (-0.3)) < 1e-12
    print("  ok: NDCG, Overlap, MRR (mean of reciprocal ranks), chance levels and rho on a hand-made example")
    print("OK")


if __name__ == "__main__":
    main()
