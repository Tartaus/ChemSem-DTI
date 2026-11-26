"""Evaluate selected checkpoints using thresholds fitted on validation only."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .data import PairDataset, make_loader
from .runtime import sha256, write_json, seed_all
from .inference import load_model, load_expert, load_readout
from .train_single_view import predict
from .metrics import compute_metrics, select_validation_threshold


@torch.no_grad()
def score_outputs(model, loader, device, single=False):
    model.eval()
    results = {}
    for batch in loader:
        output, details = model({k: v.to(device) for k, v in batch.items()})
        if not torch.isfinite(output).all():
            raise FloatingPointError("nonfinite model output")
        values = dict(prediction=output)
        if not single:
            values.update({v: details[v + "_logits"] for v in ("structure", "semantic")})
        for key, value in values.items():
            results.setdefault(key, []).append(value.cpu())
    return {k: torch.cat(v) for k, v in results.items()}


def evaluate(data_dir, out, structure=None, semantic=None, readout=None,
             expert=None, view=None, joint=None, cache_dir=None, device="cuda:0"):
    seed_all(0)
    standalone = bool(readout and not structure and not semantic and not expert and not joint)
    if expert:
        model, config = load_expert(expert, view, device)
        checkpoints = dict(expert=sha256(expert))
    elif standalone:
        model, cp = load_readout(readout, device)
        if not cp["args"].get("without_expert_base"):
            raise ValueError("a full-model readout also requires both expert checkpoints")
        config = cp["expert_config"]
        checkpoints = dict(standalone_readout=sha256(readout))
    elif joint:
        from .train_joint import load_joint
        model, config = load_joint(joint, device)
        checkpoints = dict(joint=sha256(joint))
    else:
        model, config = load_model(structure, semantic, readout, device)
        checkpoints = dict(structure=sha256(structure), semantic=sha256(semantic))
        if readout:
            checkpoints["readout"] = sha256(readout)
    # Materialize and finish the validation decision before reading test labels.
    valid = PairDataset(data_dir, "valid", config, cache_dir)
    vl = make_loader(valid, config, "valid", device)
    scores = score_outputs(model, vl, device, single=bool(expert or standalone))
    thresholds = {k: select_validation_threshold(valid.labels, v, split="valid") for k, v in scores.items()}
    selected = dict(seed=config["seed"], checkpoint_sha256=checkpoints,
        validation_inputs=valid.manifest, selection_metric="validation_auc",
        thresholds=thresholds, valid={k: compute_metrics(valid.labels, v,
            validation_threshold=thresholds[k]) for k, v in scores.items()})
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "validation_decision.json", selected)
    np.savez_compressed(folder / "validation_scores.npz", labels=valid.labels,
        original_index=np.arange(len(valid)), pair_order_sha256=valid.manifest["pair_order_sha256"],
        **{k + "_logits": v.numpy() for k, v in scores.items()})
    test = PairDataset(data_dir, "test", config, cache_dir)
    scores = score_outputs(model, make_loader(test, config, "test", device), device, single=bool(expert or standalone))
    summary = dict(selected, test_inputs=test.manifest,
        test={k: compute_metrics(test.labels, v, validation_threshold=thresholds[k])
              for k, v in scores.items()})
    write_json(folder / "test_summary.json", summary)
    np.savez_compressed(folder / "test_scores.npz", labels=test.labels,
        original_index=np.arange(len(test)), pair_order_sha256=test.manifest["pair_order_sha256"],
        **{k + "_logits": v.numpy() for k, v in scores.items()})
    print(summary["test"])
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--structure")
    p.add_argument("--semantic")
    p.add_argument("--readout")
    p.add_argument("--expert")
    p.add_argument("--view", choices=("structure", "semantic"))
    p.add_argument("--joint")
    p.add_argument("--cache-dir")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    standalone = bool(a.readout and not (a.structure or a.semantic or a.expert or a.joint))
    if not (bool(a.expert) + bool(a.joint) + bool(a.structure and a.semantic) + standalone == 1):
        p.error("choose one expert, one joint checkpoint, or a structure/semantic checkpoint pair")
    if a.expert and not a.view:
        p.error("--expert requires --view")
    evaluate(a.data_dir, a.out, a.structure, a.semantic, a.readout, a.expert, a.view,
             a.joint, a.cache_dir, a.device)


if __name__ == "__main__":
    main()
