"""Train an independent expert using validation AUROC checkpoint selection."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .data import PairDataset, make_loader
from .single_view_model import make_single_view, state_sha256
from .training import train_epoch
from .runtime import (config_path, read_json, write_json, sha256, seed_all,
                      runtime_details, source_hashes, load_checkpoint)
from .metrics import compute_metrics, select_validation_threshold, should_checkpoint


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, logits = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        output, _ = model(batch)
        if not torch.isfinite(output).all():
            raise FloatingPointError("nonfinite predictions")
        labels.append(batch["label"].cpu())
        logits.append(output.cpu())
    return torch.cat(labels).numpy(), torch.cat(logits)


def make_expert(config, view):
    arm = config.get("chemical_ablation", "full")
    if arm != "full":
        if view != "semantic":
            raise ValueError("chemical ablations apply to the semantic expert only")
        from .ablations import make_model
        return make_model(config, arm)
    return make_single_view(config, view)


def train_expert(data_dir, out, view, seed=0, device="cuda:0", config=None,
                 cache_dir=None, train_indices=None, datasets=None):
    config = dict(config or read_json(config_path("expert")))
    config["seed"] = seed
    if config["best_metric"] != "auc" or not config["deterministic"] or config["ema_decay"]:
        raise ValueError("paper protocol requires validation AUROC, deterministic execution and no EMA")
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    device, started = torch.device(device), time.time()
    train_set, valid_set = datasets or (PairDataset(data_dir, "train", config, cache_dir),
                                        PairDataset(data_dir, "valid", config, cache_dir))
    if train_indices is not None:
        from torch.utils.data import Subset
        train_set = Subset(train_set, np.asarray(train_indices).tolist())
    tl, vl = make_loader(train_set, config, "train", device), make_loader(valid_set, config, "valid", device)
    seed_all(seed)  # Reset after data preparation, before canonical construction.
    model, full_hash = make_expert(config, view)
    initial_hash = state_sha256(model.state_dict())
    model.to(device)
    write_json(folder / "training_manifest.json", dict(config=config, view=view,
        source_sha256=source_hashes(), runtime=runtime_details(device),
        initial_full_state_sha256=full_hash, initial_retained_state_sha256=initial_hash,
        training_indices=None if train_indices is None else np.asarray(train_indices).tolist(),
        train_inputs=(train_set.dataset if train_indices is not None else train_set).manifest,
        valid_inputs=valid_set.manifest, test_loaded_during_training=False))
    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    best, best_epoch, stale = -float("inf"), -1, 0
    for epoch in range(1, config["epochs"] + 1):
        training = train_epoch(model, tl, optimizer, criterion, device, epoch, config["epochs"])
        if not np.isfinite(training["loss"]):
            raise FloatingPointError("nonfinite training loss")
        scheduler.step()
        labels, logits = predict(model, vl, device)
        valid = compute_metrics(labels, logits, validation_threshold=.5)
        if should_checkpoint(valid["auc"], best, config["min_delta"]):
            best, best_epoch, stale = valid["auc"], epoch, 0
            torch.save(dict(format_version=1, model_state_dict=model.state_dict(), epoch=epoch,
                view=view, config=config, valid=valid, selection_metric="auc",
                training_role="oof" if train_indices is not None else "full",
                train_pair_order_sha256=(train_set.dataset if train_indices is not None else train_set).manifest["pair_order_sha256"],
                valid_pair_order_sha256=valid_set.manifest["pair_order_sha256"],
                initial_full_state_sha256=full_hash, initial_retained_state_sha256=initial_hash),
                folder / "model_best.pt")
        else:
            stale += 1
        row = dict(epoch=epoch, train=training, valid=valid, best_epoch=best_epoch,
                   stale=stale, elapsed_seconds=time.time() - started)
        with (folder / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        write_json(folder / "progress.json", row)
        print(json.dumps(row), flush=True)
        if config["early_stop_patience"] and stale >= config["early_stop_patience"]:
            break
    if best_epoch < 1:
        raise RuntimeError("no finite validation checkpoint")
    model.load_state_dict(load_checkpoint(folder / "model_best.pt", device)["model_state_dict"], strict=True)
    labels, logits = predict(model, vl, device)
    threshold = select_validation_threshold(labels, logits, split="valid")
    summary = dict(seed=seed, view=view, best_epoch=best_epoch, completed_epochs=epoch,
        selection_metric="validation_auc", validation=compute_metrics(labels, logits, validation_threshold=threshold),
        checkpoint_sha256=sha256(folder / "model_best.pt"), test_evaluated=False)
    np.savez_compressed(folder / "validation_scores.npz", labels=labels, logits=logits.numpy(),
                        pair_order_sha256=valid_set.manifest["pair_order_sha256"])
    write_json(folder / "validation_summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--view", choices=("structure", "semantic"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-dir")
    p.add_argument("--config", default=str(config_path("expert")))
    p.add_argument("--ablation", choices=("full", "presence_only", "no_functional_groups",
                                         "no_target_condition", "count_morgan"), default="full")
    args = p.parse_args()
    config = read_json(args.config)
    config["chemical_ablation"] = args.ablation
    train_expert(args.data_dir, args.out, args.view, args.seed, args.device, config, args.cache_dir)


if __name__ == "__main__":
    main()
