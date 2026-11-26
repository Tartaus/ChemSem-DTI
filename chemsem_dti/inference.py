"""Load the same independent experts and centered readout used in training."""
from pathlib import Path
from .runtime import load_checkpoint, sha256, check_feature_configs, read_json
import torch
from torch import nn
from .anchored_interaction import AnchoredInteractionResidual


def equal_logits(structure, semantic):
    margins = torch.stack((structure[:, 1] - structure[:, 0],
                           semantic[:, 1] - semantic[:, 0]), 1)
    return logits_from_margins(margins), margins


def logits_from_margins(margins):
    score = margins.detach().float().mean(1)
    return torch.stack((-.5 * score, .5 * score), 1)


def load_expert(path, view, device="cpu"):
    from .train_single_view import make_expert
    cp = load_checkpoint(path)
    summary_file = Path(path).with_name("validation_summary.json")
    if summary_file.is_file() and read_json(summary_file)["checkpoint_sha256"] != sha256(path):
        raise ValueError("selected expert checkpoint changed")
    found = cp.get("view", cp.get("job", {}).get("view"))
    if found != view:
        raise ValueError("wrong expert view: " + str(found))
    if cp.get("selection_metric", "auc") not in ("auc", "validation_auc"):
        raise ValueError("expert was not selected by validation AUROC")
    config = cp["config"]
    model, _ = make_expert(config, view)
    model.load_state_dict(cp["model_state_dict"], strict=True)
    model.training_role = cp.get("training_role", "oof" if cp.get("job", {}).get("fold") is not None else "full")
    model.train_pair_identity = cp.get("train_pair_order_sha256")
    model.valid_pair_identity = cp.get("valid_pair_order_sha256")
    return model.to(device).eval(), config


def load_readout(path, device="cpu", expert_paths=None):
    cp = load_checkpoint(path)
    summary_file = Path(path).with_name("validation_summary.json")
    if summary_file.is_file() and read_json(summary_file)["checkpoint_sha256"] != sha256(path):
        raise ValueError("selected readout checkpoint changed")
    if cp["selection_metric"] != "auc":
        raise ValueError("readout was not selected by validation AUROC")
    if expert_paths and "experts" in cp:
        for view, file in expert_paths.items():
            if cp["experts"][view] != sha256(file):
                raise ValueError("readout was fitted with different full experts")
    if "branch_mode" in cp["interaction_config"]:
        from .paired_readout import CalibratedRetainedInteractionResidual
        model = CalibratedRetainedInteractionResidual(**cp["interaction_config"])
    elif "fusion_mode" in cp["interaction_config"]:
        from .paired_readout import JointFusionResidual, NoExpertInteraction
        cls = NoExpertInteraction if cp.get("args", {}).get("without_expert_base") else JointFusionResidual
        model = cls(**cp["interaction_config"])
    else:
        model = AnchoredInteractionResidual(**cp["interaction_config"])
    model.load_state_dict(cp["state_dict"], strict=True)
    expected = cp.get("manifest", {}).get("anchor_metadata", {}).get("features_sha256")
    if expected and model.anchor_digest() != expected:
        raise ValueError("readout reference features differ")
    return model.to(device).eval(), cp


class ChemSemDTI(nn.Module):
    """Frozen full experts, fixed margin mean and an optional trained readout."""
    def __init__(self, structure, semantic, readout=None, without_expert_base=False):
        super().__init__()
        self.structure = structure.requires_grad_(False).eval()
        self.semantic = semantic.requires_grad_(False).eval()
        self.readout, self.without_expert_base = readout, without_expert_base

    def train(self, mode=True):
        super().train(mode)
        self.structure.eval()
        self.semantic.eval()
        return self

    def forward(self, batch):
        with torch.no_grad():
            ls, _ = self.structure(batch)
            lm, _ = self.semantic(batch)
        base, margins = equal_logits(ls, lm)
        if self.without_expert_base:
            base, margins = base * 0, margins * 0
        if self.readout is None:
            return base, dict(structure_logits=ls, semantic_logits=lm)
        output, details = self.readout(batch, margins, base_logits=base)
        return output, dict(details, structure_logits=ls, semantic_logits=lm)


def load_model(structure, semantic, readout=None, device="cpu"):
    paths = dict(structure=structure, semantic=semantic)
    sm, sc = load_expert(structure, "structure", device)
    mm, mc = load_expert(semantic, "semantic", device)
    check_feature_configs(sc, mc)
    if sm.training_role != "full" or mm.training_role != "full":
        raise ValueError("final prediction requires full experts, not OOF teachers")
    if sm.train_pair_identity and mm.train_pair_identity and sm.train_pair_identity != mm.train_pair_identity:
        raise ValueError("expert checkpoints were trained on different dataset pairs")
    if sc["seed"] != mc["seed"]:
        raise ValueError("paired experts must use the same training seed")
    head, no_base = None, False
    if readout:
        head, cp = load_readout(readout, device, paths)
        if cp["args"]["seed"] != sc["seed"]:
            raise ValueError("readout and experts use different seeds")
        no_base = cp["args"].get("without_expert_base", False)
    return ChemSemDTI(sm, mm, head, no_base).to(device).eval(), mc
