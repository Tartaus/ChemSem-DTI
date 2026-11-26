"""Paired-readout losses with the original operation order and matched controls."""
from dataclasses import dataclass
import torch
from torch.nn import functional as F
from . import ranking, target_ranking
from . import losses as adapter
PROFILES = {
    'original': dict(rank=.1, target_rank=.3, keep=.1, delta_penalty=.01, rank_warmup_epochs=1),
    'no_global_rank': dict(rank=0., target_rank=.3, keep=.1, delta_penalty=.01, rank_warmup_epochs=1),
    'no_keep_order': dict(rank=.1, target_rank=.3, keep=0., delta_penalty=.01, rank_warmup_epochs=1),
    'stabilized': dict(rank=.1, target_rank=.3, keep=0., delta_penalty=.03, rank_warmup_epochs=5),
}


@dataclass
class ObjectiveResult:
    total: torch.Tensor
    terms: dict
    counts: dict
    effective_weights: dict


def effective_profile_weights(profile, epoch=1):
    if profile not in PROFILES:
        raise ValueError('unknown objective profile')
    if type(epoch) is not int or epoch < 1:
        raise ValueError('positive integer epoch required')
    spec = PROFILES[profile]
    warmup = spec['rank_warmup_epochs']
    ramp = 1.0 if warmup <= 1 else min(1.0, float(epoch) / float(warmup))
    return dict(
        rank=spec['rank'] * ramp,
        target_rank=spec['target_rank'] * ramp,
        keep=spec['keep'],
        delta_penalty=spec['delta_penalty'],
    )


def candidate_loss(logits, evidence, labels, folds, target_groups, *, profile, epoch=1):
    weights = effective_profile_weights(profile, epoch=epoch)
    base = evidence['base_logits']
    if base.requires_grad or base.shape != logits.shape or not torch.isfinite(base).all():
        raise ValueError('finite detached equal-expert base required')
    for key in ('delta', 'structure_delta', 'semantic_delta', 'fusion_delta', 'calibration_delta'):
        if key not in evidence:
            continue
        value = evidence[key]
        if value.shape != labels.shape or not torch.isfinite(value).all():
            raise ValueError('finite aligned residuals required: ' + key)
    expected = base + torch.stack((-.5 * evidence['delta'], .5 * evidence['delta']), 1)
    if not torch.allclose(logits, expected, atol=2e-6, rtol=2e-6):
        raise ValueError('logits and residual evidence disagree')
    rank, ranking_pairs = ranking.high_negative_pair_loss(logits, labels, folds)
    target_rank, target_pairs = target_ranking.same_target_rank_loss(
        logits, labels, target_groups, folds)
    keep, protected_pairs = adapter.correct_order_loss(base, evidence['delta'], labels)
    if profile == 'stabilized':
        branch_keys = ('structure_delta', 'semantic_delta', 'fusion_delta', 'calibration_delta')
        penalty = evidence['delta'].square().mean() + .5 * sum(
            evidence[key].square().mean() for key in branch_keys if key in evidence)
    else:
        penalty = evidence['delta'].square().mean() + .5 * sum(
            evidence[key].square().mean() for key in ('structure_delta', 'semantic_delta'))
    terms = dict(
        ce=F.cross_entropy(logits, labels, label_smoothing=.04),
        rank=rank,
        target_rank=target_rank,
        keep=keep,
        delta_penalty=penalty,
    )
    total = terms['ce'] + sum(weights[name] * terms[name] for name in weights)
    if not torch.isfinite(total):
        raise FloatingPointError('nonfinite candidate loss')
    return ObjectiveResult(
        total=total,
        terms=terms,
        counts=dict(
            ranking_pairs=ranking_pairs,
            within_target_pairs=target_pairs,
            protected_pairs=protected_pairs,
        ),
        effective_weights=weights,
    )
