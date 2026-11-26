"""Aggregate per-seed test metrics with sample standard deviations."""
import argparse
import csv
from pathlib import Path
import numpy as np
from .runtime import read_json


def summarize(root, out):
    rows = []
    for file in sorted(Path(root).glob("*/*/seed*/eval_*/test_summary.json")):
        result = read_json(file)
        seed_folder, evaluation = file.parent.parent, file.parent.name
        dataset = seed_folder.parent.relative_to(root).as_posix()
        for name, metrics in result["test"].items():
            if name == "prediction":
                model = evaluation.removeprefix("eval_")
            else:
                model = evaluation.removeprefix("eval_") + "/" + name
            rows.append(dict(dataset=dataset, model=model, seed=result["seed"],
                **{k: metrics[k] for k in ("auc", "ap", "f1_val_selected", "f1_at_0_5", "mcc_val_selected")}))
    if not rows:
        raise ValueError("no reproduction test summaries found")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {}
    for row in rows:
        key = row["dataset"], row["model"]
        group = groups.setdefault(key, [])
        if any(x["seed"] == row["seed"] for x in group):
            raise ValueError("duplicate seed in aggregate")
        group.append(row)
    summaries = []
    for (dataset, model), group in groups.items():
        record = dict(dataset=dataset, model=model, seeds=len(group),
                      seed_ids=" ".join(str(x["seed"]) for x in group))
        for metric in ("auc", "ap", "f1_val_selected", "f1_at_0_5", "mcc_val_selected"):
            values = [r[metric] for r in group]
            record[metric + "_mean"] = float(np.mean(values))
            record[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        summaries.append(record)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    summarize(Path(a.runs).resolve(), a.out)


if __name__ == "__main__":
    main()
