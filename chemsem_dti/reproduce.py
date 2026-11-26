"""Train and evaluate ChemSem-DTI on user-selected datasets and random seeds."""
import argparse
import subprocess
import sys
from pathlib import Path
from .prepare_data import DATASETS, audit_data
from .runtime import config_path, read_json, write_json, sha256, source_hashes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0],
                   help="One or more random seeds; default: one run with seed 0")
    p.add_argument("--experiments", nargs="+", choices=("full", "base", "joint", "multiset", "count_morgan", "no_expert"), default=["full"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--phase", choices=("all", "train", "test"), default="all")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if any(seed < 0 for seed in a.seeds):
        p.error("random seeds must be nonnegative")
    root, output = Path(a.data_root).resolve(), Path(a.out).resolve()
    expected = read_json(config_path("benchmark_manifest"))
    for name in a.datasets:
        if audit_data(root / name) != expected[name]:
            raise ValueError("fixed benchmark differs: " + name)
    signatures = dict(source_sha256=source_hashes(),
        expert_config=sha256(config_path("expert")), readout_config=sha256(config_path("readout")),
        data={name: expected[name] for name in a.datasets})
    record = output / "reproduction_state.json"
    state = read_json(record) if record.is_file() else dict(signatures=signatures, completed={})
    if state["signatures"] != signatures:
        raise ValueError("input/code/configuration changed; use a new output directory")

    def execute(module, args, target):
        command = [sys.executable, "-B", "-m", "chemsem_dti." + module, *map(str, args)]
        print(subprocess.list2cmdline(command), flush=True)
        if a.dry_run:
            return
        key = str(target.relative_to(output))
        old = state["completed"].get(key)
        if old:
            if old["command"] != command or not target.is_file() or old["sha256"] != sha256(target):
                raise ValueError("completed step changed: " + key)
            return
        subprocess.run(command, check=True)
        state["completed"][key] = dict(command=command, sha256=sha256(target))
        write_json(record, state)

    def job(dataset, seed):
        folder = output / dataset / ("seed%d" % seed)
        common = ["--data-dir", root / dataset, "--device", a.device]
        s, m = folder / "structure/model_best.pt", folder / "semantic/model_best.pt"
        pair = ["--structure", s, "--semantic", m]
        return folder, common, pair

    # Complete all requested training/validation before the first test command.
    if a.phase in ("all", "train"):
        for dataset in a.datasets:
            for seed in a.seeds:
                folder, common, pair = job(dataset, seed)
                for view in ("structure", "semantic"):
                    execute("train_single_view", common + ["--view", view, "--seed", seed,
                        "--out", folder / view], folder / view / "validation_summary.json")
                if "full" in a.experiments:
                    oof = folder / "oof"
                    execute("oof", common + ["--seed", seed, "--out", oof], oof / "oof_receipt.json")
                    execute("train", common + pair + ["--oof", oof / "oof_scores.npz",
                        "--out", folder / "full"], folder / "full/validation_summary.json")
                if "no_expert" in a.experiments:
                    execute("train", common + ["--without-expert-base", "--seed", seed,
                        "--out", folder / "no_expert"], folder / "no_expert/validation_summary.json")
                if "joint" in a.experiments:
                    execute("train_joint", common + ["--seed", seed, "--out", folder / "joint"],
                            folder / "joint/validation_summary.json")
                arms = []
                if "multiset" in a.experiments:
                    arms += ["presence_only", "no_functional_groups", "no_target_condition"]
                if "count_morgan" in a.experiments:
                    arms += ["count_morgan"]
                for arm in arms:
                    execute("train_single_view", common + ["--view", "semantic", "--ablation", arm,
                        "--seed", seed, "--out", folder / arm], folder / arm / "validation_summary.json")
    if a.phase in ("all", "test"):
        for dataset in a.datasets:
            for seed in a.seeds:
                folder, common, pair = job(dataset, seed)
                if "base" in a.experiments:
                    execute("evaluate", common + pair + ["--out", folder / "eval_base"],
                            folder / "eval_base/test_summary.json")
                for experiment in a.experiments:
                    if experiment == "full":
                        args = pair + ["--readout", folder / experiment / "interaction_best.pt"]
                    elif experiment == "no_expert":
                        args = ["--readout", folder / experiment / "interaction_best.pt"]
                    elif experiment == "joint":
                        args = ["--joint", folder / "joint/model_best.pt"]
                    else:
                        continue
                    execute("evaluate", common + args + ["--out", folder / ("eval_" + experiment)],
                            folder / ("eval_" + experiment) / "test_summary.json")
                arms = (["presence_only", "no_functional_groups", "no_target_condition"]
                        if "multiset" in a.experiments else [])
                if "count_morgan" in a.experiments:
                    arms += ["count_morgan"]
                for arm in arms:
                    execute("evaluate", common + ["--structure", pair[1], "--semantic",
                        folder / arm / "model_best.pt", "--out", folder / ("eval_" + arm)],
                        folder / ("eval_" + arm) / "test_summary.json")


if __name__ == "__main__":
    main()
