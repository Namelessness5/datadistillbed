"""Every command launcher runs argument lists without a shell: a job whose arguments contain shell metacharacters
reaches the program unchanged; the sweep's job states tell done, incomplete and not launched apart.
    python tests/test_launchers.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from domainbed.scripts import command_launchers   # noqa: E402
from domainbed.scripts.sweep import Job             # noqa: E402


def main():
    tmp = tempfile.mkdtemp(prefix="dd_launch_")
    for name, fn in command_launchers.REGISTRY.items():
        if name in ("dummy", "debug"):
            continue
        out = os.path.join(tmp, name + ".txt")
        cmd = [sys.executable, "-c", "import sys; open(sys.argv[1], 'w').write(sys.argv[2])", out, "echo $HOME; rm -rf *"]
        if name == "multi_task_multi_gpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"; fn([cmd], num_task_per_gpu=1)
        elif name == "multi_gpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"; fn([cmd])
        else:
            fn([cmd])
        assert open(out).read() == "echo $HOME; rm -rf *", name
        print(f"  ok: {name} launcher ran the argument list without a shell")
        os.remove(out)
        try:
            fn([[sys.executable, "-c", "raise SystemExit(7)"], cmd])
        except RuntimeError as exc:
            assert "exit 7" in str(exc) and os.path.exists(out), name
        else:
            raise AssertionError(f"{name} suppressed a failed training job")
    command_launchers.dummy_launcher([["echo", "x"]])
    try:
        command_launchers.local_launcher(["python -m x"]); raise AssertionError("a shell string must be refused")
    except TypeError:
        print("  ok: shell strings are refused")
    args = dict(dataset="CIFAR10", algorithm="ERM", test_envs=[1], hparams_seed=1, trial_seed=0, data_dir="d", epochs=1, seed=3)
    j = Job(args, tmp); assert j.state == Job.NOT_LAUNCHED and j.command[1:3] == ["-m", "domainbed.scripts.train"]
    os.makedirs(j.output_dir); assert Job(args, tmp).state == Job.INCOMPLETE
    open(os.path.join(j.output_dir, "done"), "w").write("done"); assert Job(args, tmp).state == Job.DONE
    print("  ok: job states not launched / incomplete / done")
    j128 = Job(args, tmp, extra_args=[("resolution", "128")]); j224 = Job(args, tmp, extra_args=[("resolution", "224")])
    assert j128.output_dir != j224.output_dir != j.output_dir, "the run identity must include the extra trainer arguments"
    assert Job(args, tmp, extra_args=[("resolution", "128")]).output_dir == j128.output_dir
    print("  ok: the run identity includes --train_arg and --train_flag")
    print("OK")


if __name__ == "__main__":
    main()
