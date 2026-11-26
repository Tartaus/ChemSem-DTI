"""Explicit F1/AP reporting contract. No training or checkpoint selection changes."""
import math
import numpy as np
import torch
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

SCHEMA_VERSION = 'dti_binary_metrics_v2'
MAIN_METRICS = ('auc', 'ap', 'f1_val_selected', 'f1_at_0_5', 'mcc_val_selected')


def checked_inputs(labels, logits):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError('nonempty binary labels required')
    if len(np.unique(labels)) != 2:
        raise ValueError('both classes required for AUC/AP')
    values = torch.as_tensor(logits, dtype=torch.float32).detach().cpu()
    if values.shape != (len(labels), 2) or not torch.isfinite(values).all():
        raise ValueError('finite [N,2] logits required')
    probabilities = torch.softmax(values, -1)[:, 1].numpy()
    return labels.astype(np.int64), probabilities


def select_validation_threshold(labels, logits, *, split):
    if split != 'valid':
        raise ValueError('threshold search is allowed on validation only')
    labels, probabilities = checked_inputs(labels, logits)
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.nanargmax(values))]) if len(thresholds) else .5


def compute_metrics(labels, logits, *, validation_threshold):
    """Use a previously selected validation threshold; never optimize it here."""
    if not math.isfinite(validation_threshold) or not 0 <= validation_threshold <= 1:
        raise ValueError('finite frozen validation probability threshold in [0,1] required')
    labels, probabilities = checked_inputs(labels, logits)
    chosen = probabilities >= validation_threshold
    fixed = probabilities >= .5
    tp = int(np.sum(chosen & (labels == 1)))
    fp = int(np.sum(chosen & (labels == 0)))
    tn = int(np.sum(~chosen & (labels == 0)))
    fn = int(np.sum(~chosen & (labels == 1)))
    return dict(
        auc=float(roc_auc_score(labels, probabilities)),
        ap=float(average_precision_score(labels, probabilities)),
        f1_val_selected=float(f1_score(labels, chosen, zero_division=0)),
        f1_at_0_5=float(f1_score(labels, fixed, zero_division=0)),
        mcc_val_selected=float(matthews_corrcoef(labels, chosen)),
        precision_val_selected=float(precision_score(labels, chosen, zero_division=0)),
        recall_val_selected=float(recall_score(labels, chosen, zero_division=0)),
        predicted_positive_fraction=float(chosen.mean()),
        all_positive_f1=float(2 * labels.mean() / (1 + labels.mean())),
        validation_threshold=float(validation_threshold),
        threshold_source='selected_checkpoint_validation_only', positive_label=1,
        decision_rule='score >= threshold', count=len(labels), positive_count=int(labels.sum()),
        confusion_val_selected=dict(tp=tp, fp=fp, tn=tn, fn=fn))


def explicit_legacy_metrics(metrics, *, format_name):
    """Map only a declared legacy schema; never guess what ambiguous `f1` means."""
    if format_name == 'v49':
        names = dict(auc='auc', ap='aupr', f1_at_0_5='f1', f1_val_selected='val_calibrated_f1')
    elif format_name == 'a6000_rows':
        names = dict(auc='auc', ap='ap', f1_at_0_5='f1_fixed', f1_val_selected='f1_calibrated')
    else:
        raise ValueError('explicit supported legacy format required')
    result = {}
    for new, old in names.items():
        value = float(metrics[old])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('invalid metric: ' + old)
        result[new] = value
        if new in metrics and abs(float(metrics[new]) - value) > 1e-12:
            raise ValueError('conflicting old/new metric fields: ' + new)
    return result


def should_checkpoint(score, best_score, min_delta=1e-4):
    return math.isfinite(score) and score > best_score + min_delta
