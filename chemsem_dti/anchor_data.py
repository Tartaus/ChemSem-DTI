"""Label-blind fixed references, selected exclusively from training entities."""
import hashlib
import json
import numpy as np
import torch

DRUG_KEYS = ('node_feats','node_mask','edge_index','edge_attr','edge_mask','semantic_tokens','semantic_mask')
PROTEIN_KEYS = ('target_tokens','target_token_mask')

def tensor_digest(bank):
    h = hashlib.sha256()
    for k,v in sorted(bank.items()):
        a=v.detach().cpu().contiguous().numpy()
        h.update(k.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()

def build_anchors(dataset, seed, count=4):
    if dataset.split!='train':raise ValueError('references must come from training split')
    if count<2:raise ValueError('at least two references required')
    # Sampling is uniform over unique valid entities, never labels or pair frequency.
    drugs=[i for i,(g,s) in enumerate(zip(dataset.graphs,dataset.semantic)) if g['node_mask'].any() and s['semantic_mask'].any()]
    proteins=[i for i,p in enumerate(dataset.proteins) if p['target_token_mask'].any()]
    if min(len(drugs),len(proteins))<count:raise ValueError('insufficient training entities')
    rng=np.random.RandomState(seed+490016)
    di=rng.choice(drugs,count,replace=False).tolist();pi=rng.choice(proteins,count,replace=False).tolist()
    bank={}
    for k in DRUG_KEYS:
        bank[k]=torch.stack([(dataset.graphs[i] if k in dataset.graphs[i] else dataset.semantic[i])[k] for i in di])
    for k in PROTEIN_KEYS:bank[k]=torch.stack([dataset.proteins[i][k] for i in pi])
    spec={k:{'shape':list(v.shape),'dtype':str(v.dtype).split('.')[-1]} for k,v in bank.items()}
    meta={'source_split':'train','count_per_entity':count,'drug_indices':di,'protein_indices':pi,
          'sampling':'uniform_unique_valid_entities_without_labels','features_sha256':tensor_digest(bank),
          'train_pair_identity':dataset.manifest['pair_order_sha256'],'labels_used_for_selection':False,
          'reference_pairs_assigned_labels':False}
    return bank,spec,meta

def parameter_digest(model):
    return tensor_digest(dict(model.named_parameters()))
