"""Structural and semantic local cross-attention readout modules."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def mean(x,mask):
    return x.masked_fill(~mask.unsqueeze(-1),0).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
def maximum(x,mask):
    v=x.masked_fill(~mask.unsqueeze(-1),-torch.inf).max(1).values
    return torch.where(mask.any(1,keepdim=True),v,torch.zeros_like(v))

class AtomEncoder(nn.Module):
    def __init__(self,atom_dim,bond_dim,hidden):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(atom_dim,hidden),nn.LayerNorm(hidden),nn.GELU())
        self.neighbors=nn.ModuleList([nn.Linear(hidden,hidden,bias=False) for _ in range(2)])
        self.bonds=nn.ModuleList([nn.Linear(bond_dim,hidden,bias=False) for _ in range(2)])
        self.norms=nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
    def forward(self,batch):
        mask=batch['node_mask'].bool();n=mask.shape[1]
        x=self.project(batch['node_feats'].float().masked_fill(~mask.unsqueeze(-1),0)).masked_fill(~mask.unsqueeze(-1),0)
        edge=batch['edge_index'].long();src,dst=edge[...,0],edge[...,1]
        valid=batch['edge_mask'].bool() & (src>=0)&(src<n)&(dst>=0)&(dst<n)
        src=src.clamp(0,n-1);dst=dst.clamp(0,n-1)
        valid=valid&mask.gather(1,src)&mask.gather(1,dst)
        source=F.one_hot(src,num_classes=n).to(x.dtype)
        incidence=F.one_hot(dst,num_classes=n).to(x.dtype)*valid.unsqueeze(-1)
        degree=incidence.sum(1).unsqueeze(-1).clamp(min=1)
        bonds=batch['edge_attr'].float().masked_fill(~valid.unsqueeze(-1),0)
        for neighbor,bond,norm in zip(self.neighbors,self.bonds,self.norms):
            message=F.gelu(neighbor(torch.bmm(source,x))+bond(bonds)).masked_fill(~valid.unsqueeze(-1),0)
            x=norm(x+torch.bmm(incidence.transpose(1,2),message)/degree).masked_fill(~mask.unsqueeze(-1),0)
        return x

class SemanticEncoder(nn.Module):
    def __init__(self,vocab,hidden,dropout):
        super().__init__()
        self.embedding=nn.Embedding(vocab,hidden,padding_idx=0)
        self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(hidden*2,hidden*2),nn.GELU(),
            nn.Dropout(dropout),nn.Linear(hidden*2,hidden),nn.LayerNorm(hidden)) for _ in range(2)])
    def forward(self,tokens,mask):
        tokens=tokens.long().masked_fill(~mask,0)
        x=self.embedding(tokens).masked_fill(~mask.unsqueeze(-1),0)
        for block in self.blocks:
            context=mean(x,mask).unsqueeze(1).expand_as(x)
            x=(x+block(torch.cat((x,context),-1))).masked_fill(~mask.unsqueeze(-1),0)
        return x

class Retrieval(nn.Module):
    def __init__(self,hidden,heads,temperature):
        super().__init__()
        self.heads=heads;self.temperature=temperature
        self.query=nn.Linear(hidden,hidden,bias=False)
        self.key=nn.Linear(hidden,hidden,bias=False)
    def forward(self,drug,protein,protein_mask):
        b,q,h=drug.shape;k=protein.shape[1];d=h//self.heads
        queries=F.normalize(self.query(drug).view(b,q,self.heads,d),dim=-1)
        keys=F.normalize(self.key(protein).view(b,k,self.heads,d),dim=-1)
        scores=torch.einsum('bqhd,bkhd->bhqk',queries,keys)/self.temperature
        scores=scores.masked_fill(~protein_mask[:,None,None,:],torch.finfo(scores.dtype).min)
        weights=F.softmax(scores,-1)*protein_mask[:,None,None,:]
        weights=weights/weights.sum(-1,keepdim=True).clamp(min=1e-8)
        values=protein.view(b,k,self.heads,d)
        return torch.einsum('bhqk,bkhd->bqhd',weights,values).reshape(b,q,h)

class DualInteractionResidual(nn.Module):
    def __init__(self,semantic_vocab,atom_dim=32,bond_dim=10,protein_dim=512,
                 hidden_dim=64,heads=4,dropout=.2,temperature=.2,output_scale=.5):
        super().__init__()
        if hidden_dim<4 or heads<1 or hidden_dim%heads or not math.isfinite(temperature) or temperature<=0:
            raise ValueError('invalid attention dimension/temperature')
        if semantic_vocab<2 or not 0<=dropout<1 or not math.isfinite(output_scale) or output_scale<=0:
            raise ValueError('invalid semantic vocabulary/dropout/output scale')
        self.output_scale=output_scale
        self.atoms=AtomEncoder(atom_dim,bond_dim,hidden_dim)
        self.semantic=SemanticEncoder(semantic_vocab,hidden_dim,dropout)
        self.protein_structure=nn.Sequential(nn.LayerNorm(protein_dim),nn.Linear(protein_dim,hidden_dim,bias=False))
        self.protein_semantic=nn.Sequential(nn.LayerNorm(protein_dim),nn.Linear(protein_dim,hidden_dim,bias=False))
        self.struct_retrieval=Retrieval(hidden_dim,heads,temperature)
        self.semantic_retrieval=Retrieval(hidden_dim,heads,temperature)
        self.structure_head=nn.Sequential(nn.LayerNorm(hidden_dim*2),nn.Linear(hidden_dim*2,hidden_dim),
            nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,1,bias=False))
        self.semantic_head=nn.Sequential(nn.LayerNorm(hidden_dim*3),nn.Linear(hidden_dim*3,hidden_dim),
            nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_dim,1,bias=False))
        nn.init.zeros_(self.structure_head[-1].weight);nn.init.zeros_(self.semantic_head[-1].weight)
        self.intercept=nn.Parameter(torch.zeros(()))

    @staticmethod
    def base_logits(margins):
        if margins.ndim!=2 or margins.shape[1]!=2 or not torch.isfinite(margins).all():
            raise ValueError('finite ordered two-expert margins required')
        score=margins.detach().float().mean(1)
        return torch.stack((-.5*score,.5*score),1)

    def forward(self,batch,margins,base_logits=None,enabled=True):
        expected=self.base_logits(margins)
        base=expected if base_logits is None else base_logits.detach()
        if base.shape!=expected.shape or not torch.isfinite(base).all():raise ValueError('invalid aligned equal-score baseline')
        if not torch.allclose(base,expected,atol=2e-6,rtol=2e-6):raise ValueError('provided baseline is not fixed equal expert logits')
        am=batch['node_mask'].bool();pm=batch['target_token_mask'].bool();sm=batch['semantic_mask'].bool()
        if am.shape[0]!=len(base) or pm.shape[0]!=len(base) or sm.shape[0]!=len(base):raise ValueError('batch length differs')
        raw=batch['target_tokens'].float().masked_fill(~pm.unsqueeze(-1),0)
        atoms=self.atoms(batch);sem=self.semantic(batch['semantic_tokens'],sm)
        ps=self.protein_structure(raw).masked_fill(~pm.unsqueeze(-1),0)
        pmem=self.protein_semantic(raw).masked_fill(~pm.unsqueeze(-1),0)
        # Structure emphasizes context retrieved by local atoms minus the
        # protein's uniform background. Semantics additionally retains the
        # global chemical-property x protein context interaction.
        cs=self.struct_retrieval(atoms,ps,pm)-mean(ps,pm).unsqueeze(1)
        si=F.normalize(atoms,dim=-1)*cs
        cm=self.semantic_retrieval(sem,pmem,pm)
        mi=F.normalize(sem,dim=-1)*(cm-mean(pmem,pm).unsqueeze(1))
        coarse=mean(sem,sm)*mean(pmem,pm)
        sd=self.output_scale*self.structure_head(torch.cat((mean(si,am),maximum(si,am)),-1)).squeeze(-1)
        md=self.output_scale*self.semantic_head(torch.cat((mean(mi,sm),maximum(mi,sm),coarse),-1)).squeeze(-1)
        sd=sd.masked_fill(~(am.any(1)&pm.any(1)),0)
        md=md.masked_fill(~(sm.any(1)&pm.any(1)),0)
        present=(am.any(1)|sm.any(1))&pm.any(1)
        delta=(sd+md+self.intercept).masked_fill(~present,0)
        if not enabled:delta=delta*0;sd=sd*0;md=md*0
        logits=base+torch.stack((-.5*delta,.5*delta),1)
        return logits,{'base_logits':base,'delta':delta,'structure_delta':sd,'semantic_delta':md}

class FrozenExpertInteraction(nn.Module):
    def __init__(self,structure,semantic,interaction):
        super().__init__();self.structure=structure.requires_grad_(False).eval()
        self.semantic=semantic.requires_grad_(False).eval();self.interaction=interaction
    def train(self,mode=True):
        super().train(mode);self.structure.eval();self.semantic.eval();return self
    def forward(self,batch,enabled=True):
        with torch.no_grad():
            ls,_=self.structure(batch);lm,_=self.semantic(batch)
            if ls.shape!=lm.shape or ls.ndim!=2 or ls.shape[1]!=2:raise ValueError('aligned independent expert logits required')
            margins=torch.stack((ls[:,1]-ls[:,0],lm[:,1]-lm[:,0]),1)
        return self.interaction(batch,margins,enabled=enabled)
