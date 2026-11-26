"""Macro same-target ranking: a target-only offset cancels from every pair gap."""
import numpy as np
import torch
from torch.nn import functional as F

def same_target_rank_loss(logits,labels,groups,folds):
    if (labels.ndim!=1 or groups.shape!=labels.shape or folds.shape!=labels.shape
            or labels.dtype!=torch.long or groups.dtype!=torch.long or folds.dtype!=torch.long):
        raise ValueError('aligned integer labels, targets and folds required')
    if not ((labels==0)|(labels==1)).all() or (folds<0).any() or folds.unique().numel()!=1:
        raise ValueError('binary labels and one OOF fold required')
    if logits.shape!=(len(labels),2) or not torch.isfinite(logits).all():raise ValueError('finite binary logits required')
    score=logits[:,1]-logits[:,0];losses=[];pairs=0
    for group in groups.unique():
        mask=groups==group;positive=score[mask&(labels==1)];negative=score[mask&(labels==0)]
        if not len(positive) or not len(negative):continue
        centered_negative=negative.detach()-score[mask].detach().mean()
        emphasis=.5/len(negative)+.5*F.softmax(torch.tanh(centered_negative/2),0)
        losses.append((F.softplus(negative[None,:]-positive[:,None])*emphasis[None,:]).sum(1).mean())
        pairs+=len(positive)*len(negative)
    return (torch.stack(losses).mean() if losses else score.sum()*0),pairs

def target_rank_diagnostics(labels,groups,base,adapted):
    from sklearn.metrics import roc_auc_score,average_precision_score
    y=np.asarray(labels);g=np.asarray(groups)
    b=(base[:,1]-base[:,0]).detach().cpu().numpy()
    a=(adapted[:,1]-adapted[:,0]).detach().cpu().numpy()
    records=[]
    for target in np.unique(g):
        ids=np.flatnonzero(g==target)
        if len(np.unique(y[ids]))<2:continue
        pairs=int(y[ids].sum())*int(len(ids)-y[ids].sum())
        records.append({'target':int(target),'count':len(ids),'pairs':pairs,
            'base_auc':float(roc_auc_score(y[ids],b[ids])),'adapted_auc':float(roc_auc_score(y[ids],a[ids])),
            'base_ap':float(average_precision_score(y[ids],b[ids])),'adapted_ap':float(average_precision_score(y[ids],a[ids]))})
    result={'all_targets':len(np.unique(g)),'mixed_targets':len(records),
            'mixed_rows':sum(r['count'] for r in records),'within_target_pairs':sum(r['pairs'] for r in records)}
    for prefix in ('base','adapted'):
        result[prefix]={'macro_auc':float(np.mean([r[prefix+'_auc'] for r in records])) if records else None,
            'macro_ap':float(np.mean([r[prefix+'_ap'] for r in records])) if records else None,
            'pair_weighted_auc':float(np.average([r[prefix+'_auc'] for r in records],weights=[r['pairs'] for r in records])) if records else None}
    return result
