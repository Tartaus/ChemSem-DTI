"""Optional order-preservation control; disabled in the main configuration."""
import torch
from torch.nn import functional as F

def correct_order_loss(base_logits, delta, labels, margin=0.2):
    """Protect originally correct positive-negative orders within ONE OOF fold.

    Caller supplies a fold-homogeneous batch. No teacher errors are distilled.
    This is a training constraint, not a guarantee on unseen pairs.
    """
    scores = (base_logits[:, 1] - base_logits[:, 0]).detach()
    positive, negative = labels == 1, labels == 0
    if not positive.any() or not negative.any():
        return delta.sum() * 0, 0
    old_gap = scores[positive, None] - scores[negative].unsqueeze(0)
    eligible = old_gap > 0
    if not eligible.any():
        return delta.sum() * 0, 0
    new_gap = old_gap + delta[positive, None] - delta[negative].unsqueeze(0)
    required = old_gap.clamp(max=margin)
    loss = F.relu(required[eligible] - new_gap[eligible]).square().mean()
    return loss, int(eligible.sum().item())
