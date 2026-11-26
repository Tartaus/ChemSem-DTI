"""Fit the optional centered readout on frozen, protein-grouped OOF evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import PairDataset, make_loader
from .runtime import (config_path, read_json, write_json, sha256, seed_all,
                      runtime_details, source_hashes, load_checkpoint)
from .inference import load_model, equal_logits
from .train_single_view import predict as predict_expert
from .oof import load_oof, choose_folds
from .anchor_data import parameter_digest
from .paired_readout import (CalibratedRetainedInteractionResidual, JointFusionResidual,
                            NoExpertInteraction, build_references)
from .target_batch import TargetFoldBatchSampler
from .objective import candidate_loss, effective_profile_weights
from .metrics import compute_metrics, select_validation_threshold, should_checkpoint


@torch.no_grad()
def predict_readout(model, loader, base, margins, device):
    model.eval()
    corrected = torch.empty_like(base)
    for batch in loader:
        ids = batch["sample_index"]
        features = {k: v.to(device) for k, v in batch.items()}
        logits, _ = model(features, margins[ids].to(device), base_logits=base[ids].to(device))
        corrected[ids] = logits.cpu()
    if not torch.isfinite(corrected).all():
        raise FloatingPointError("nonfinite readout predictions")
    return corrected


def train_readout(data_dir, out, structure=None, semantic=None, oof=None, config=None,
                  cache_dir=None, device="cuda:0", without_expert_base=False, expert_config=None, seed=0):
    settings = dict(config or read_json(config_path("readout")))
    objective_profile = settings.get("objective_profile", "no_keep_order")
    profile_weights = effective_profile_weights(objective_profile)
    for key, name in (("rank_weight", "rank"), ("target_rank_weight", "target_rank"),
                      ("keep_weight", "keep"), ("delta_weight", "delta_penalty")):
        if settings[key] != profile_weights[name]:
            raise ValueError("loss configuration differs from its named objective profile: " + key)
    if settings["label_smoothing"] != .04:
        raise ValueError("published readout objectives use label smoothing 0.04")
    if without_expert_base:
        expert_config = dict(expert_config or read_json(config_path("expert")), seed=seed)
        wrapper = None
    else:
        wrapper, expert_config = load_model(structure, semantic, device=device)
        seed = expert_config["seed"]
    train = PairDataset(data_dir, "train", expert_config, cache_dir)
    valid = PairDataset(data_dir, "valid", expert_config, cache_dir)
    if wrapper is not None:
        for model in (wrapper.structure, wrapper.semantic):
            if model.train_pair_identity and model.train_pair_identity != train.manifest["pair_order_sha256"]:
                raise ValueError("full expert training data differ from readout data")
            if model.valid_pair_identity and model.valid_pair_identity != valid.manifest["pair_order_sha256"]:
                raise ValueError("full expert validation data differ from readout data")
    if without_expert_base:
        folds, _ = choose_folds(train, seed)
        base = margins = torch.zeros(len(train), 2)
        vb = vm = torch.zeros(len(valid), 2)
    else:
        # The public CLI adds an explicit full-arm field; all effective values match.
        receipt = read_json(Path(oof).with_name("oof_receipt.json"))
        from .runtime import check_feature_configs
        check_feature_configs(receipt["feature_config"], expert_config)
        for key, value in receipt["feature_config"].items():
            if key != "chemical_ablation" and expert_config.get(key) != value:
                raise ValueError("OOF expert hyperparameters differ: " + key)
        branches, folds, _ = load_oof(oof, train, seed, receipt["feature_config"])
        base, margins = equal_logits(branches["structure"], branches["semantic"])
        vl = make_loader(valid, expert_config, "valid", device)
        valid_branches = {}
        for view in ("structure", "semantic"):
            _, valid_branches[view] = predict_expert(getattr(wrapper, view), vl, device)
        vb, vm = equal_logits(valid_branches["structure"], valid_branches["semantic"])
    anchors, spec, anchor_metadata = build_references(train, reference_seed=settings["reference_seed"],
                                                     count=settings["anchor_count"])
    seed_all(seed, strict=True)
    sampler = TargetFoldBatchSampler(folds, train.protein_indices, train.labels,
                                     settings["batch_size"], seed)
    tl = DataLoader(train, batch_sampler=sampler, num_workers=0,
                    generator=torch.Generator().manual_seed(seed + 101))
    # Same readout validation batch size and RNG offset as the original training.
    vl = DataLoader(valid, batch_size=settings["batch_size"], shuffle=False, num_workers=0,
                    generator=torch.Generator().manual_seed(seed + 202))
    implementation = settings.get("implementation", "auto")
    if implementation == "auto":
        benchmark = read_json(config_path("benchmark_manifest"))
        matches = [name for name, splits in benchmark.items()
                   if splits["train"]["pair_order_sha256"] == train.manifest["pair_order_sha256"]]
        implementation = "anchored" if matches and matches[0] != "bindingdb/cluster" else "decomposed"
    if without_expert_base:
        implementation = "anchored"
    model_config = dict(semantic_vocab=train.semantic_vocab, heads=settings["heads"],
        atom_dim=train.graphs[0]["node_feats"].shape[-1],
        bond_dim=train.graphs[0]["edge_attr"].shape[-1], protein_dim=expert_config["target_dim"],
        hidden_dim=settings["hidden_dim"], dropout=settings["dropout"],
        temperature=settings["temperature"], output_scale=settings["output_scale"],
        condition=settings["condition"], anchor_spec=spec, fusion_mode="baseline",
        fusion_rank=settings["fusion_rank"])
    if implementation == "decomposed":
        model_config.update(branch_mode="dual_equal", retention_init=.25)
        model = CalibratedRetainedInteractionResidual(**model_config).to(device)
    elif implementation == "anchored":
        cls = NoExpertInteraction if without_expert_base else JointFusionResidual
        model = cls(**model_config).to(device)
    else:
        raise ValueError("unknown readout implementation")
    model.install_anchors(anchors)
    args = dict(settings, seed=seed, without_expert_base=without_expert_base, implementation=implementation)
    experts = {} if without_expert_base else {v: sha256(p) for v, p in dict(structure=structure, semantic=semantic).items()}
    manifest = dict(anchor_metadata=anchor_metadata, train_inputs=train.manifest,
        valid_inputs=valid.manifest, source_sha256=source_hashes(), runtime=runtime_details(device),
        initial_parameter_sha256=parameter_digest(model), oof_sha256=None if without_expert_base else sha256(oof),
        base_recipe="zero_control" if without_expert_base else "fixed_equal_expert_logits",
        official_test_read_during_training=False)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "training_manifest.json", dict(manifest, args=args, interaction_config=model_config))
    if not torch.equal(predict_readout(model, vl, vb, vm, device), vb):
        raise AssertionError("zero-initialized readout changed the base")
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=settings["epochs"])
    best, best_epoch, stale = -float("inf"), -1, 0
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        sampler.epoch = epoch - 1
        total, items = 0., 0
        for batch in tl:
            ids = batch["sample_index"]
            labels = batch["label"].to(device)
            features = {k: v.to(device) for k, v in batch.items()}
            b, m = base[ids].to(device), margins[ids].to(device)
            fold = torch.from_numpy(folds[ids.numpy()]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, evidence = model(features, m, base_logits=b)
            objective = candidate_loss(logits, evidence, labels, fold, batch["target_group"].to(device),
                                        profile=objective_profile, epoch=epoch)
            loss = objective.total
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite readout loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 5.)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite readout gradients")
            optimizer.step()
            items += len(ids)
            total += float(loss.detach()) * len(ids)
        if items != len(train):
            raise AssertionError("readout epoch does not cover every training row")
        scheduler.step()
        corrected = predict_readout(model, vl, vb, vm, device)
        metric = compute_metrics(valid.labels, corrected, validation_threshold=.5)
        if should_checkpoint(metric["auc"], best, settings["min_delta"]):
            best, best_epoch, stale = metric["auc"], epoch, 0
            torch.save(dict(format_version=1, state_dict=model.state_dict(),
                interaction_config=model_config, args=args, epoch=epoch,
                selection_metric="auc", valid=metric, manifest=manifest, experts=experts,
                expert_config=expert_config),
                folder / "interaction_best.pt")
        else:
            stale += 1
        row = dict(epoch=epoch, loss=total / items, valid=metric, best_epoch=best_epoch, stale=stale)
        with (folder / "epochs.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row), flush=True)
        if settings["patience"] and stale >= settings["patience"]:
            break
    if best_epoch < 1:
        raise RuntimeError("no finite validation-AUROC checkpoint")
    model.load_state_dict(load_checkpoint(folder / "interaction_best.pt")["state_dict"], strict=True)
    corrected = predict_readout(model, vl, vb, vm, device)
    threshold = select_validation_threshold(valid.labels, corrected, split="valid")
    write_json(folder / "validation_summary.json", dict(seed=seed, best_epoch=best_epoch,
        completed_epochs=epoch, selection_metric="validation_auc", test_evaluated=False,
        validation=compute_metrics(valid.labels, corrected, validation_threshold=threshold),
        checkpoint_sha256=sha256(folder / "interaction_best.pt")))
    np.savez_compressed(folder / "validation_scores.npz", labels=valid.labels,
        logits=corrected.numpy(), base_logits=vb.numpy(), pair_order_sha256=valid.manifest["pair_order_sha256"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "out"):
        p.add_argument("--" + name, required=True)
    for name in ("structure", "semantic", "oof"):
        p.add_argument("--" + name)
    p.add_argument("--seed", type=int, default=0, help="Seed for the zero-base ablation")
    p.add_argument("--expert-config", default=str(config_path("expert")), help="Feature config for zero-base ablation")
    p.add_argument("--cache-dir")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--config", default=str(config_path("readout")))
    p.add_argument("--without-expert-base", action="store_true", help="Published zero-base ablation")
    a = p.parse_args()
    if not a.without_expert_base and not (a.structure and a.semantic and a.oof):
        p.error("full readout requires --structure, --semantic and --oof")
    train_readout(a.data_dir, a.out, a.structure, a.semantic, a.oof, read_json(a.config),
                  a.cache_dir, a.device, a.without_expert_base, read_json(a.expert_config), a.seed)


if __name__ == "__main__":
    main()
