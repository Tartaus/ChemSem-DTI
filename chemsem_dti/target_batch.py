"""Train-only target grouping, one OOF teacher fold and exact once-per-epoch coverage."""
import numpy as np
from torch.utils.data import Sampler

class TargetFoldBatchSampler(Sampler):
    def __init__(self,folds,groups,labels,batch_size=128,seed=0):
        self.folds=np.asarray(folds);self.groups=np.asarray(groups);self.labels=np.asarray(labels)
        if self.folds.ndim!=1 or self.groups.shape!=self.folds.shape or self.labels.shape!=self.folds.shape:
            raise ValueError('aligned folds, targets and labels required')
        if not all(np.issubdtype(a.dtype,np.integer) for a in (self.folds,self.groups,self.labels)):
            raise ValueError('integer metadata required')
        if (self.folds<0).any() or not np.isin(self.labels,[0,1]).all() or batch_size<2:
            raise ValueError('invalid folds/labels/batch size')
        for g in np.unique(self.groups):
            if len(np.unique(self.folds[self.groups==g]))!=1:raise ValueError('target crosses held-out teacher folds')
        self.batch_size=int(batch_size);self.seed=int(seed);self.epoch=0
    def _batches(self):
        rng=np.random.default_rng(self.seed+self.epoch);all_batches=[]
        for fold in sorted(np.unique(self.folds)):
            chunks=[]
            for group in np.unique(self.groups[self.folds==fold]):
                ids=np.flatnonzero((self.groups==group)&(self.folds==fold))
                # Evenly interleave classes within a large target without
                # oversampling. Each original class count is preserved exactly.
                positions=[];ordered=[]
                for label in (0,1):
                    part=ids[self.labels[ids]==label].copy();rng.shuffle(part)
                    if len(part):
                        positions.extend(((np.arange(len(part))+rng.random())/len(part)).tolist())
                        ordered.extend(part.tolist())
                ordered=np.asarray(ordered,dtype=np.int64)[np.argsort(positions,kind='stable')]
                chunks.extend(ordered[i:i+self.batch_size].tolist() for i in range(0,len(ordered),self.batch_size))
            rng.shuffle(chunks);batch=[]
            for chunk in chunks:
                if batch and len(batch)+len(chunk)>self.batch_size:
                    all_batches.append(batch);batch=[]
                batch.extend(chunk)
            if batch:all_batches.append(batch)
        # Shuffle batches, never mix rows from different teacher folds.
        rng.shuffle(all_batches)
        return all_batches
    def __len__(self):return len(self._batches())
    def __iter__(self):return iter(self._batches())
