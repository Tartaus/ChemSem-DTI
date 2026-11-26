"""Bounded emphasis on high scoring labeled negatives; no discrete mining."""
import torch
from torch.nn import functional as F


def high_negative_pair_loss(logits, labels, fold_ids):
    if labels.ndim != 1 or labels.dtype != torch.long or not ((labels == 0) | (labels == 1)).all():
        raise ValueError('binary long labels required')
    if (fold_ids.shape != labels.shape or fold_ids.dtype not in (torch.int32, torch.int64)
            or (fold_ids < 0).any() or fold_ids.unique().numel() != 1):
        raise ValueError('each ranking batch must use one verified OOF teacher fold')
    if logits.shape != (len(labels), 2) or not torch.isfinite(logits).all():
        raise ValueError('finite aligned binary logits required')
    score = logits[:, 1] - logits[:, 0]
    pos, neg = score[labels == 1], score[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return score.sum() * 0, 0
    # Detached bounded emphasis: relative softmax weights never exceed exp(2).
    # The uniform half still covers all registered negatives and reduces
    # sensitivity to mislabeled high-scoring negatives. No test target mining.
    emphasis = torch.softmax(torch.tanh(neg.detach() / 2.0), dim=0)
    weights = 0.5 / neg.numel() + 0.5 * emphasis
    losses = F.softplus(neg.unsqueeze(0) - pos.unsqueeze(1))
    return (losses * weights.unsqueeze(0)).sum(1).mean(), pos.numel() * neg.numel()
