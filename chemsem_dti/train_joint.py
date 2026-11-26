"""Matched joint-supervision comparator with a shared validation checkpoint."""
import argparse
import json
from pathlib import Path
from .data import PairDataset, make_loader
import torch
from .joint_model import JointEqualExperts, joint_loss
from .train_single_view import predict
from .runtime import (config_path, read_json, write_json, sha256, seed_all,
                      source_hashes, runtime_details, load_checkpoint)
from .metrics import compute_metrics, select_validation_threshold, should_checkpoint


def load_joint(path, device="cpu"):
    cp = load_checkpoint(path)
    config = cp["config"]
    model = JointEqualExperts(config)
    model.load_state_dict(cp["state_dict"], strict=True)
    return model.to(device).eval(), config


def train_joint(data_dir, out, seed, config, device="cuda:0", cache_dir=None):
    config = dict(config, seed=seed)
    train, valid = PairDataset(data_dir, "train", config, cache_dir), PairDataset(data_dir, "valid", config, cache_dir)
    tl, vl = make_loader(train, config, "train", device), make_loader(valid, config, "valid", device)
    seed_all(seed)
    model = JointEqualExperts(config).to(device)
    optimizers = [torch.optim.AdamW(model.branches[v].parameters(), lr=config["lr"],
                                   weight_decay=config["weight_decay"]) for v in ("structure", "semantic")]
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=config["epochs"]) for o in optimizers]
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "training_manifest.json", dict(config=config, initial=model.initial,
        train_inputs=train.manifest, valid_inputs=valid.manifest, source_sha256=source_hashes(),
        runtime=runtime_details(device), official_test_read_during_training=False))
    best, best_epoch, stale = -float("inf"), -1, 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        for batch in tl:
            batch = {k: v.to(device) for k, v in batch.items()}
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            logits, reps = model(batch)
            loss, _ = joint_loss(model, logits, reps, batch, criterion, epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite joint loss")
            loss.backward()
            for view in ("structure", "semantic"):
                norm = torch.nn.utils.clip_grad_norm_(model.branches[view].parameters(), 5.)
                if not torch.isfinite(norm):
                    raise FloatingPointError("nonfinite joint gradient")
            for optimizer in optimizers:
                optimizer.step()
        for scheduler in schedulers:
            scheduler.step()
        labels, logits = predict(model, vl, device)
        metric = compute_metrics(labels, logits, validation_threshold=.5)
        if should_checkpoint(metric["auc"], best, config["min_delta"]):
            best, best_epoch, stale = metric["auc"], epoch, 0
            torch.save(dict(format_version=1, state_dict=model.state_dict(), config=config,
                epoch=epoch, selection_metric="auc", valid=metric), folder / "model_best.pt")
        else:
            stale += 1
        row = dict(epoch=epoch, valid=metric, best_epoch=best_epoch, stale=stale)
        with (folder / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if config["early_stop_patience"] and stale >= config["early_stop_patience"]:
            break
    model, _ = load_joint(folder / "model_best.pt", device)
    labels, logits = predict(model, vl, device)
    threshold = select_validation_threshold(labels, logits, split="valid")
    write_json(folder / "validation_summary.json", dict(seed=seed, best_epoch=best_epoch,
        completed_epochs=epoch, selection_metric="validation_auc", test_evaluated=False,
        validation=compute_metrics(labels, logits, validation_threshold=threshold),
        checkpoint_sha256=sha256(folder / "model_best.pt")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default=str(config_path("expert")))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-dir")
    a = p.parse_args()
    train_joint(a.data_dir, a.out, a.seed, read_json(a.config), a.device, a.cache_dir)


if __name__ == "__main__":
    main()
