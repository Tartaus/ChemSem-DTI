"""Independent view-specific DTI experts with reproducible initialization."""
import hashlib
import inspect
import math

import numpy as np
import torch
from torch import nn

from .encoders import (
    DecoupledDTINet, chemical_semantic_vocab_size, gradient_reverse,
    _interaction_features,
)

VIEWS = ("structure", "semantic")


def state_sha256(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def make_canonical(config):
    names = set(inspect.signature(DecoupledDTINet).parameters) - {"self"}
    kwargs = {key: value for key, value in config.items() if key in names}
    kwargs["fragment_vocab"] = chemical_semantic_vocab_size(config["ecfp_bins"])
    kwargs["env_classes"] = config["env_bins"]
    model = DecoupledDTINet(**kwargs)
    model.semantic_encoder.token_dropout = config["semantic_token_dropout"]
    model.branch_dropout = config["branch_dropout"]
    return model


class SingleViewDTINet(nn.Module):
    def __init__(self, canonical, view, config):
        super().__init__()
        if view not in VIEWS:
            raise ValueError("unsupported single view")
        self.view = view
        self.ablation_mode = "no_semantic" if view == "structure" else "no_topology"
        self.target_encoder = canonical.target_encoder
        self.env_grl_lambda = config["env_grl_lambda"]
        self.env_classes = config["env_bins"]
        if view == "structure":
            names = ["structure_encoder", "target_to_structure", "structure_pair",
                     "structure_head", "structure_env_head"]
        else:
            names = ["semantic_encoder", "target_to_semantic", "target_semantic_query",
                     "target_conditioned_semantic", "semantic_pair", "semantic_head",
                     "semantic_env_head"]
            self.semantic_condition_logit = canonical.semantic_condition_logit
            self.semantic_condition_max = canonical.semantic_condition_max
        for name in names:
            setattr(self, name, getattr(canonical, name))
        for name in ["semantic_env_loss_weight", "structure_env_loss_weight",
                     "env_rex_weight", "env_min_count", "env_warmup_epochs", "env_ramp_epochs"]:
            setattr(self, name, config[name])
        # A single main head is fully supervised once; no extra copy of its CE.
        self.branch_loss_weight = self.branch_loss_final_weight = 0.
        self.branch_loss_decay_epochs = 0
        self.decouple_weight = 0.
        self.fusion_guard_weight = self.gate_balance_weight = 0.

    def forward(self, batch):
        if self.view == "structure":
            drug = self.structure_encoder(batch["node_feats"], batch["edge_index"],
                                          batch["edge_attr"], batch["edge_mask"],
                                          batch["node_mask"])
            target, protein_attention = self.target_encoder(
                batch["target"], batch.get("target_tokens"), batch.get("target_token_mask"))
            pair = self.structure_pair(_interaction_features(
                drug, self.target_to_structure(target)))
            logits = self.structure_head(pair)
            return logits, {"structure": drug, "target": target,
                            "structure_logits": logits,
                            "structure_env_logits": self.structure_env_head(drug),
                            "protein_token_attention": protein_attention}

        global_drug, tokens = self.semantic_encoder(
            batch["semantic_tokens"], batch["semantic_mask"], return_tokens=True)
        target, protein_attention = self.target_encoder(
            batch["target"], batch.get("target_tokens"), batch.get("target_token_mask"))
        query = self.target_semantic_query(target).unsqueeze(1)
        scores = (tokens * query).sum(-1) / math.sqrt(max(1, tokens.size(-1)))
        scores = scores.masked_fill(~batch["semantic_mask"], -1e9)
        attention = torch.softmax(scores, 1) * batch["semantic_mask"].float()
        attention = attention / attention.sum(1, keepdim=True).clamp(min=1e-8)
        target_drug = torch.bmm(attention.unsqueeze(1), tokens).squeeze(1)
        conditioned = self.target_conditioned_semantic(torch.cat([global_drug, target_drug], -1))
        alpha = self.semantic_condition_max * torch.sigmoid(self.semantic_condition_logit)
        drug = global_drug + alpha * (conditioned - global_drug)
        pair = self.semantic_pair(_interaction_features(drug, self.target_to_semantic(target)))
        logits = self.semantic_head(pair)
        return logits, {"chemical_semantic": drug, "target": target,
                        "semantic_logits": logits,
                        "semantic_env_logits": self.semantic_env_head(
                            gradient_reverse(drug, self.env_grl_lambda)),
                        "semantic_condition_alpha": alpha,
                        "semantic_token_attention": attention,
                        "protein_token_attention": protein_attention}


def make_single_view(config, view):
    canonical = make_canonical(config)
    initial_full_hash = state_sha256(canonical.state_dict())
    single = SingleViewDTINet(canonical, view, config)
    # All retained modules come from the canonical *untrained* initialization.
    for name, tensor in single.state_dict().items():
        if not torch.equal(tensor, canonical.state_dict()[name]):
            raise AssertionError("initial retained parameter differs: " + name)
    return single, initial_full_hash
