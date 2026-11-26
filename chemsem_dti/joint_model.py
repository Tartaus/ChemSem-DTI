"""Same two independent expert modules; couple their main training objective."""
import torch
from torch import nn
from .single_view_model import make_single_view,state_sha256
from .training import scheduled_weight,environment_risk_variance_loss

def equal_logits(ls,lm):
    score=torch.stack((ls[:,1]-ls[:,0],lm[:,1]-lm[:,0]),1).mean(1)
    return torch.stack((-.5*score,.5*score),1)

class JointEqualExperts(nn.Module):
    def __init__(self,config):
        super().__init__();self.branches=nn.ModuleDict();self.initial={};self.cpu_rng={};self.cuda_rng={}
        for view in ('structure','semantic'):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config['seed'])
                branch,canonical=make_single_view(config,view)
                self.cpu_rng[view]=torch.get_rng_state().clone()
            self.branches[view]=branch
            self.initial[view]=dict(canonical=canonical,retained=state_sha256(branch.state_dict()),parameters=sum(p.numel() for p in branch.parameters()))
        self.seed=config['seed']
        left={p.data_ptr() for p in self.branches['structure'].parameters()}
        assert not left.intersection(p.data_ptr() for p in self.branches['semantic'].parameters())
    def branch_forward(self,view,batch):
        branch=self.branches[view]
        if not self.training:return branch(batch)
        device=next(branch.parameters()).device;devices=[device.index] if device.type=='cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu_rng[view])
            if devices:
                if view not in self.cuda_rng:self.cuda_rng[view]=torch.Generator(device=device).manual_seed(self.seed).get_state()
                torch.cuda.set_rng_state(self.cuda_rng[view],device)
            result=branch(batch);self.cpu_rng[view]=torch.get_rng_state().clone()
            if devices:self.cuda_rng[view]=torch.cuda.get_rng_state(device).clone()
        return result
    def forward(self,batch):
        ls,rs=self.branch_forward('structure',batch);lm,rm=self.branch_forward('semantic',batch)
        return equal_logits(ls,lm),dict(structure_logits=ls,semantic_logits=lm,structure_reps=rs,semantic_reps=rm)

def auxiliary_loss(branch,reps,batch,criterion,epoch):
    """Exactly the applicable auxiliary losses of each historical single expert."""
    env=batch.get('env');zero=reps[branch.view+'_logits'].sum()*0
    if env is None:return zero
    scale=dict(epoch=epoch,warmup_epochs=branch.env_warmup_epochs,ramp_epochs=branch.env_ramp_epochs)
    loss=zero;name=branch.view+'_env_logits';weight=getattr(branch,branch.view+'_env_loss_weight')
    coefficient=scheduled_weight(weight,**scale)
    if coefficient>0 and reps[name].shape[-1]>1:loss=loss+coefficient*criterion(reps[name],env)
    if branch.view=='semantic':
        coefficient=scheduled_weight(branch.env_rex_weight,**scale)
        if coefficient>0:loss=loss+coefficient*environment_risk_variance_loss(reps['semantic_logits'],batch['label'],env,criterion,min_count=branch.env_min_count)
    return loss

def joint_loss(model,logits,reps,batch,criterion,epoch):
    # Sum of two branch CEs is replaced by 2*CE(mean logits). The factor two
    # matches per-branch main-gradient scale when the two predictions coincide.
    ce=2*criterion(logits,batch['label'])
    aux=sum(auxiliary_loss(model.branches[v],reps[v+'_reps'],batch,criterion,epoch) for v in ('structure','semantic'))
    return ce+aux,dict(main_ce=ce,auxiliary=aux)
