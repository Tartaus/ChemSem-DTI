"""Published chemical-property interventions and count-Morgan control."""
import numpy as np
import torch
from torch import nn
from rdkit import Chem
from rdkit.Chem import AllChem
from .single_view_model import SingleViewDTINet, make_canonical, state_sha256
from .encoders import FG_PATTERNS, gradient_reverse, _interaction_features
ARMS = ('presence_only', 'no_functional_groups', 'no_target_condition')
BITS = 2048
def transform_tokens(tokens,mask,arm):
    """Intervene AFTER the original 128-token crop; never refill hidden tokens.

    presence_only removes multiplicity, not descriptor-derived count information.
    no_functional_groups removes explicit SMARTS tokens, not all implicit motifs.
    """
    t=np.asarray(tokens);m=np.asarray(mask,dtype=bool)
    assert t.shape==m.shape and t.ndim==1
    if arm in ('full','no_target_condition','count_morgan'):return t.copy(),m.copy()
    assert arm in ARMS
    values=t[m].tolist()
    if arm=='presence_only':values=list(dict.fromkeys(values))
    elif arm=='no_functional_groups':values=[x for x in values if not 1<=x<=len(FG_PATTERNS)]
    result=np.zeros_like(t);valid=np.zeros_like(m)
    result[:len(values)]=values;valid[:len(values)]=True
    assert valid.any() or not m.any(),'ablation unexpectedly removed every valid token'
    return result,valid


class SemanticAblation(SingleViewDTINet):
    def __init__(self,canonical,config,arm):
        super().__init__(canonical,'semantic',config)
        self.chemical_ablation=arm
        if arm=='no_target_condition':
            # Retain original initialized state names for traceability, but exclude
            # the bypassed query/readout parameters from optimization.
            for name,p in self.named_parameters():
                if name=='semantic_condition_logit' or name.startswith(('target_semantic_query.','target_conditioned_semantic.')):
                    p.requires_grad_(False)

    def forward(self,batch):
        if self.chemical_ablation!='no_target_condition':return super().forward(batch)
        drug=self.semantic_encoder(batch['semantic_tokens'],batch['semantic_mask'])
        target,protein_attention=self.target_encoder(batch['target'],batch.get('target_tokens'),batch.get('target_token_mask'))
        pair=self.semantic_pair(_interaction_features(drug,self.target_to_semantic(target)))
        logits=self.semantic_head(pair)
        return logits,dict(chemical_semantic=drug,target=target,semantic_logits=logits,
            semantic_env_logits=self.semantic_env_head(gradient_reverse(drug,self.env_grl_lambda)),
            protein_token_attention=protein_attention)


def count_morgan(smiles):
    mol=Chem.MolFromSmiles(str(smiles))
    if mol is None:raise ValueError('invalid SMILES in fixed dataset')
    # Sparse integer counts, folded into 2048 bins; never binarize or normalize.
    fp=AllChem.GetHashedMorganFingerprint(mol,2,nBits=BITS,useChirality=False,
        useBondTypes=True,useFeatures=False,includeRedundantEnvironments=False)
    result=np.zeros(BITS,dtype=np.float32)
    for k,v in fp.GetNonzeroElements().items():result[k]=v
    assert np.isfinite(result).all() and result.sum()>0
    return result


class CountMorganExpert(SingleViewDTINet):
    def __init__(self,canonical,config):
        super().__init__(canonical,'semantic',config)
        # Construct the entire original network first, preserving the seeded
        # initialization of the shared protein adapter and interaction heads.
        dim=config['set_dim']
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(100000+int(config['seed']))
            self.semantic_encoder=nn.Sequential(nn.Linear(BITS,dim),nn.GELU(),
                nn.Dropout(config['dropout']),nn.LayerNorm(dim),
                nn.Linear(dim,dim),nn.GELU(),nn.Dropout(config['dropout']),nn.LayerNorm(dim))
        for name in ['target_semantic_query','target_conditioned_semantic','semantic_condition_logit']:
            delattr(self,name)

    def forward(self,batch):
        drug=self.semantic_encoder(batch['morgan_counts'])
        target,attention=self.target_encoder(batch['target'],batch.get('target_tokens'),batch.get('target_token_mask'))
        pair=self.semantic_pair(_interaction_features(drug,self.target_to_semantic(target)))
        logits=self.semantic_head(pair)
        return logits,dict(chemical_semantic=drug,target=target,semantic_logits=logits,
            semantic_env_logits=self.semantic_env_head(gradient_reverse(drug,self.env_grl_lambda)),
            protein_token_attention=attention)


def make_model(config, arm):
    if arm not in ARMS + ('count_morgan',):
        raise ValueError('unknown chemical ablation')
    canonical = make_canonical(config)
    initial = state_sha256(canonical.state_dict())
    model = CountMorganExpert(canonical, config) if arm == 'count_morgan' else SemanticAblation(canonical, config, arm)
    return model, initial
