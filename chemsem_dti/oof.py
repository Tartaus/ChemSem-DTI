"""Train three protein-grouped expert folds and export aligned OOF predictions."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Subset
from .data import PairDataset, make_loader
from .train_single_view import train_expert, predict
from .runtime import config_path, read_json, write_json, sha256


def assign_folds(sequences, labels, seed=2209, seed_trials=32):
    """Original training-only balancing search; no validation/test outcomes used."""
    groups = np.asarray([hashlib.sha1(x.encode("utf-8")).hexdigest() for x in sequences])
    best_score, best_splits, selected = float("inf"), None, None
    target_rate, target_size = float(labels.mean()), len(labels) / 3
    for candidate in range(seed, seed + seed_trials):
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=candidate)
        splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
        rates = [float(labels[held].mean()) for _, held in splits]
        if not all(0 < rate < 1 for rate in rates):
            continue
        score = max(abs(rate - target_rate) for rate in rates)
        score += .10 * max(abs(len(held) / target_size - 1) for _, held in splits)
        if score < best_score:
            best_score, best_splits, selected = score, splits, candidate
    if best_splits is None:
        raise ValueError("no valid three-fold protein grouping")
    folds = np.full(len(labels), -1, dtype=np.int64)
    for fold, (_, held) in enumerate(best_splits):
        folds[held] = fold
    return folds, selected


def validate_folds(folds, sequences):
    folds = np.asarray(folds)
    if folds.shape != (len(sequences),) or not np.issubdtype(folds.dtype, np.integer) or set(folds.tolist()) != {0, 1, 2}:
        raise ValueError("exactly three folds with one assignment per training row required")
    grouped = {}
    for sequence, fold in zip(sequences, folds):
        if sequence in grouped and grouped[sequence] != int(fold):
            raise ValueError("complete protein sequence crosses OOF folds")
        grouped[sequence] = int(fold)


def choose_folds(dataset, seed, assignment=None):
    if assignment:
        file = Path(assignment)
        if file.suffix == ".npz":
            with np.load(file, allow_pickle=False) as pack:
                folds = pack["fold_ids"].copy()
        else:
            folds = np.load(file, allow_pickle=False)
        metadata = dict(source="explicit_assignment", sha256=sha256(file))
    else:
        folder = config_path("expert").parent / "oof_folds"
        records = read_json(folder / "manifest.json") if (folder / "manifest.json").is_file() else {}
        matches = [x for x in records.values() if x["seed"] == seed and
                   x["train_pair_order_sha256"] == dataset.manifest["pair_order_sha256"]]
        if matches:
            metadata = matches[0]
            file = folder / metadata["file"]
            if sha256(file) != metadata["sha256"]:
                raise ValueError("packaged historical OOF assignment changed")
            with np.load(file, allow_pickle=False) as pack:
                folds = pack["fold_ids"].copy()
        else:
            fold_seed = 2209 + 100 * seed
            folds, selected = assign_folds(dataset.sequences, dataset.labels, seed=fold_seed)
            metadata = dict(source="training_only_balancing_search", search_seed=fold_seed,
                            selected_fold_seed=selected, seed_trials=32)
    validate_folds(folds, dataset.sequences)
    return folds, metadata


def generate(data_dir, out, seed, config, device, cache_dir=None, assignment=None):
    from .inference import load_expert
    run = Path(out)
    run.mkdir(parents=True, exist_ok=True)
    train = PairDataset(data_dir, "train", config, cache_dir)
    valid = PairDataset(data_dir, "valid", config, cache_dir)
    folds, fold_metadata = choose_folds(train, seed, assignment)
    np.save(run / "fold_assignment.npy", folds, allow_pickle=False)
    branches = {v: np.empty((len(train), 2), np.float32) for v in ("structure", "semantic")}
    records = []
    for fold in range(3):
        fit, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        record = dict(fold=fold, fit_indices=fit.tolist(), heldout_indices=held.tolist(), checkpoints={})
        for view in branches:
            folder = run / ("fold%d" % fold) / view
            if not (folder / "validation_summary.json").is_file():
                train_expert(data_dir, folder, view, seed, device, config, cache_dir,
                             train_indices=fit, datasets=(train, valid))
            manifest = read_json(folder / "training_manifest.json")
            if (manifest["training_indices"] != fit.tolist() or manifest["config"] != dict(config, seed=seed)
                or manifest["view"] != view or manifest["train_inputs"] != train.manifest
                or manifest["valid_inputs"] != valid.manifest):
                raise ValueError("OOF run metadata differs from the requested experiment")
            model, _ = load_expert(folder / "model_best.pt", view, device)
            labels, logits = predict(model, make_loader(Subset(train, held.tolist()), dict(config, seed=seed), "oof", device), device)
            if not np.array_equal(labels, train.labels[held]):
                raise ValueError("OOF label/order mismatch")
            branches[view][held] = logits.numpy()
            record["checkpoints"][view] = sha256(folder / "model_best.pt")
        records.append(record)
    file = run / "oof_scores.npz"
    np.savez_compressed(file, labels=train.labels, original_index=np.arange(len(train)), folds=folds,
        pair_order_sha256=train.manifest["pair_order_sha256"],
        structure_logits=branches["structure"], semantic_logits=branches["semantic"])
    write_json(run / "oof_receipt.json", dict(seed=seed, scores_sha256=sha256(file),
        train_inputs=train.manifest, feature_config=config, folds=records,
        fold_assignment=fold_metadata))


def load_oof(path, dataset, seed, config):
    file = Path(path)
    receipt = read_json(file.with_name("oof_receipt.json"))
    if (receipt["scores_sha256"] != sha256(file) or receipt["seed"] != seed
        or receipt["train_inputs"] != dataset.manifest or receipt["feature_config"] != config):
        raise ValueError("OOF receipt, seed, configuration or feature identity differs")
    with np.load(file, allow_pickle=False) as pack:
        folds = pack["folds"].copy()
        validate_folds(folds, dataset.sequences)
        if (not np.array_equal(pack["labels"], dataset.labels)
            or not np.array_equal(pack["original_index"], np.arange(len(dataset)))
            or str(pack["pair_order_sha256"].item()) != dataset.manifest["pair_order_sha256"]):
            raise ValueError("OOF sample identity/order differs")
        branches = {v: torch.from_numpy(pack[v + "_logits"].copy()) for v in ("structure", "semantic")}
        for value in branches.values():
            if value.shape != (len(dataset), 2) or not torch.isfinite(value).all():
                raise ValueError("invalid OOF logits")
    if len(receipt["folds"]) != 3:
        raise ValueError("incomplete OOF training receipt")
    for fold, record in enumerate(receipt["folds"]):
        if (record["fold"] != fold or record["fit_indices"] != np.flatnonzero(folds != fold).tolist()
            or record["heldout_indices"] != np.flatnonzero(folds == fold).tolist()):
            raise ValueError("OOF fit/held membership is not complementary")
    return branches, folds, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default=str(config_path("expert")))
    p.add_argument("--cache-dir")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--fold-assignment", help="Optional original per-row .npy fold IDs")
    a = p.parse_args()
    config = read_json(a.config)
    config["seed"] = a.seed
    generate(a.data_dir, a.out, a.seed, config, a.device, a.cache_dir, a.fold_assignment)


if __name__ == "__main__":
    main()
