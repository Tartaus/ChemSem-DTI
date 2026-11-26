"""Finite training-reference projection of residual scores, with matched controls.

centered: f(d,p)-mean_a f(d,P_a)-mean_a f(D_a,p)+mean_ab f(D_a,P_b).
This removes additive components on the finite reference product, not every
population prior. The original global intercept remains outside the projection.
"""
import torch
from torch.utils.checkpoint import checkpoint
from .dual_interaction import DualInteractionResidual as Original, mean, maximum
from torch.nn import functional as F
from .anchor_data import DRUG_KEYS,PROTEIN_KEYS,tensor_digest

CONDITIONS=('raw_control','centered','additive_control')

def project_terms(direct,drug_background,protein_background,joint_background):
    return direct-drug_background.mean(1)-protein_background.mean(1)+joint_background.mean(1)

class AnchoredInteractionResidual(Original):
    def __init__(self,*args,condition='centered',anchor_spec=None,**kwargs):
        super().__init__(*args,**kwargs)
        if condition not in CONDITIONS:raise ValueError('unknown readout condition')
        if not anchor_spec or set(anchor_spec)!=set(DRUG_KEYS+PROTEIN_KEYS):raise ValueError('complete reference spec required')
        counts={v['shape'][0] for v in anchor_spec.values()}
        if len(counts)!=1 or next(iter(counts))<2:raise ValueError('invalid reference count')
        self.condition=condition;self.anchor_count=next(iter(counts))
        for k,v in anchor_spec.items():
            dtype=getattr(torch,v['dtype'])
            self.register_buffer('anchor_'+k,torch.zeros(v['shape'],dtype=dtype))

    def install_anchors(self,bank):
        for k in DRUG_KEYS+PROTEIN_KEYS:
            target=getattr(self,'anchor_'+k);value=bank[k]
            if target.shape!=value.shape or target.dtype!=value.dtype:raise ValueError('reference pack differs')
            target.copy_(value.to(target.device))

    def anchor_digest(self):
        return tensor_digest({k:getattr(self,'anchor_'+k) for k in DRUG_KEYS+PROTEIN_KEYS})

    def encode(self,batch):
        am=batch['node_mask'].bool();pm=batch['target_token_mask'].bool();sm=batch['semantic_mask'].bool()
        raw=batch['target_tokens'].float().masked_fill(~pm.unsqueeze(-1),0)
        atoms=self.atoms(batch);sem=self.semantic(batch['semantic_tokens'],sm)
        ps=self.protein_structure(raw).masked_fill(~pm.unsqueeze(-1),0)
        pt=self.protein_semantic(raw).masked_fill(~pm.unsqueeze(-1),0)
        return atoms,sem,ps,pt,am,sm,pm

    def pair_features(self,a,s,p,t,am,sm,pm):
        cs=self.struct_retrieval(a,p,pm)-mean(p,pm).unsqueeze(1)
        si=F.normalize(a,dim=-1)*cs
        cm=self.semantic_retrieval(s,t,pm)
        mi=F.normalize(s,dim=-1)*(cm-mean(t,pm).unsqueeze(1))
        coarse=mean(s,sm)*mean(t,pm)
        return torch.cat((mean(si,am),maximum(si,am)),-1),torch.cat((mean(mi,sm),maximum(mi,sm),coarse),-1)

    def pair(self,*features):
        # Attention intermediates are recomputed in backward, bounding activation memory.
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.pair_features,*features,preserve_rng_state=False,use_reentrant=True)
        return self.pair_features(*features)

    @staticmethod
    def hidden(head,x):return head[2](head[1](head[0](x)))

    def direct_head(self,head,x):
        hidden=self.hidden(head,x)
        if self.training and head[3].p:
            devices=[hidden.device.index] if hidden.is_cuda else []
            # Capture the same dropout draw without advancing global RNG twice.
            with torch.random.fork_rng(devices=devices):mask=head[3](torch.ones_like(hidden))
        else:mask=torch.ones_like(hidden)
        output=head[4](head[3](hidden)).squeeze(-1)*self.output_scale
        return output,mask

    def background_head(self,head,x,mask):
        # One query-specific mask is shared by all four counterterms.
        return self.output_scale*head[4](self.hidden(head,x)*mask).squeeze(-1)

    def forward(self,batch,margins,base_logits=None,enabled=True):
        if self.condition=='raw_control':return super().forward(batch,margins,base_logits,enabled)
        expected=self.base_logits(margins);base=expected if base_logits is None else base_logits.detach()
        if base.shape!=expected.shape or not torch.isfinite(base).all() or not torch.allclose(base,expected,atol=2e-6,rtol=2e-6):
            raise ValueError('fixed equal-expert baseline required')
        q=self.encode(batch);a,s,p,t,am,sm,pm=q
        if len(a)!=len(base):raise ValueError('batch length differs')
        if self.condition=='additive_control':
            # Query/key projections are retained and used, with identical parameter
            # count, but every term depends on one entity only (no cross attention).
            da=self.struct_retrieval.query(a);pp=self.struct_retrieval.key(p)
            ds=self.semantic_retrieval.query(s);pt=self.semantic_retrieval.key(t)
            sf=torch.cat((mean(da,am),maximum(da,am)),-1)
            mf=torch.cat((mean(ds,sm),maximum(ds,sm),mean(ds,sm)),-1)
            sd,ms=self.direct_head(self.structure_head,sf);md,mm=self.direct_head(self.semantic_head,mf)
            sd=sd+self.background_head(self.structure_head,torch.cat((mean(pp,pm),maximum(pp,pm)),-1),ms)
            md=md+self.background_head(self.semantic_head,torch.cat((mean(pt,pm),maximum(pt,pm),mean(pt,pm)),-1),mm)
        else:
            sf,mf=self.pair(*q)
            sd,ms=self.direct_head(self.structure_head,sf);md,mm=self.direct_head(self.semantic_head,mf)
            # The auxiliary reference encoding is stochastic during training, but
            # does not consume the query's subsequent RNG stream. Reuse it in every
            # counterterm so additive nuisance functions cancel algebraically.
            devices=[a.device.index] if a.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                ref=self.encode({k:getattr(self,'anchor_'+k) for k in DRUG_KEYS+PROTEIN_KEYS})
            ra,rs,rp,rt,ram,rsm,rpm=ref;n=len(base);k=self.anchor_count
            rows=[[],[]];cols=[[],[]]
            for j in range(k):
                expand=lambda x:x[j:j+1].expand(n,*x.shape[1:])
                f,g=self.pair(a,s,expand(rp),expand(rt),am,sm,expand(rpm))
                rows[0].append(self.background_head(self.structure_head,f,ms));rows[1].append(self.background_head(self.semantic_head,g,mm))
                f,g=self.pair(expand(ra),expand(rs),p,t,expand(ram),expand(rsm),pm)
                cols[0].append(self.background_head(self.structure_head,f,ms));cols[1].append(self.background_head(self.semantic_head,g,mm))
            # The small reference cross-product is shared across query samples.
            di=torch.arange(k,device=a.device).repeat_interleave(k);pi=torch.arange(k,device=a.device).repeat(k)
            f,g=self.pair(ra[di],rs[di],rp[pi],rt[pi],ram[di],rsm[di],rpm[pi])
            joint=[]
            for head,x,mask in ((self.structure_head,f,ms),(self.semantic_head,g,mm)):
                hidden=self.hidden(head,x)
                values=self.output_scale*head[4](hidden.unsqueeze(0)*mask.unsqueeze(1)).squeeze(-1)
                joint.append(values)
            sd=project_terms(sd,torch.stack(rows[0],1),torch.stack(cols[0],1),joint[0])
            md=project_terms(md,torch.stack(rows[1],1),torch.stack(cols[1],1),joint[1])
        sd=sd.masked_fill(~(am.any(1)&pm.any(1)),0);md=md.masked_fill(~(sm.any(1)&pm.any(1)),0)
        present=(am.any(1)|sm.any(1))&pm.any(1)
        delta=(sd+md+self.intercept).masked_fill(~present,0)
        if not enabled:delta=delta*0;sd=sd*0;md=md*0
        return base+torch.stack((-.5*delta,.5*delta),1),{'base_logits':base,'delta':delta,'structure_delta':sd,'semantic_delta':md}
