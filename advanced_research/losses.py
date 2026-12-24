"""Independent implementation of PerMix v1 equations 1-9; not authors' code.

Source: Choi and Choi, arXiv:2610.31434v1, 2026, CC BY4.0 paper.
Missing positive anchors contribute zero to the batch mean, a documented
extension for degenerate batches; the balanced training sampler avoids them.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F

def ratio_logits(cosine,labels,ratio,margin=.4,scale=30.):
 if cosine.ndim!=2 or cosine.shape[1]<2:raise ValueError('At least two classes required')
 if ratio.shape!=labels.shape or bool(((ratio<0)|(ratio>1)).any()):raise ValueError('Invalid dominant ratio')
 c=cosine.clamp(-1+1e-7,1-1e-7)
 target=c.gather(1,labels[:,None])[:,0]
 phi=target*math.cos(margin)-(1-target.square()).clamp_min(0).sqrt()*math.sin(margin)
 changed=ratio*phi+(1-ratio)*target
 return scale*c.scatter(1,labels[:,None],changed[:,None])

def ratio_loss(logits,labels,ratio):
 if logits.ndim!=2 or logits.shape[1]<2:raise ValueError('Single-ID probability objective is degenerate')
 if ratio.shape!=labels.shape or bool(((ratio<0)|(ratio>1)).any()):raise ValueError('Invalid ratio')
 target=logits.gather(1,labels[:,None])[:,0]
 rest=logits.masked_fill(F.one_hot(labels,logits.shape[1]).bool(),-torch.inf).logsumexp(1)
 normalizer=torch.logaddexp(target,rest)
 # Equivalent to equation6; avoids log(1-softmax) and catastrophic saturation.
 return (ratio*(normalizer-target)+(1-ratio)*(normalizer-rest)).mean()

def dominance_loss(embeddings,labels,temperature=.02):
 if temperature<=0:raise ValueError('Positive temperature required')
 b=len(labels)
 if b<2:return embeddings.sum()*0
 z=F.normalize(embeddings,dim=1)
 sim=z@z.T/temperature
 diagonal=torch.eye(b,dtype=torch.bool,device=z.device)
 positive=labels[:,None].eq(labels[None,:])&~diagonal
 count=positive.sum(1)
 log_probability=sim-sim.masked_fill(diagonal,-torch.inf).logsumexp(1,keepdim=True)
 per_anchor=-(log_probability.masked_fill(~positive,0).sum(1)/count.clamp_min(1))
 return per_anchor.mean()

def mix_plan(labels,rng):
 y=labels.detach().cpu().numpy();b=len(y)
 if b<2:raise ValueError('Mixing requires at least two samples')
 indices=np.repeat(np.arange(b)[:,None],4,axis=1)
 weights=np.zeros((b,4),dtype=np.float32)
 for i in range(b):
  r=int(rng.integers(1,min(3,b-1)+1));partners=rng.choice(b-1,r,replace=False);partners+=partners>=i
  alpha=rng.dirichlet(np.full(r+1,.5));largest=int(alpha.argmax())
  remaining=np.delete(alpha,largest);rng.shuffle(remaining)
  indices[i,1:r+1]=partners;weights[i,:r+1]=np.r_[alpha[largest],remaining]
 # The exact same-class mass is bounded; float32 summation can exceed1 by1ULP.
 ratio=np.clip((weights*(y[indices]==y[:,None])).sum(1),0.,1.)
 return dict(indices=torch.from_numpy(indices),weights=torch.from_numpy(weights),ratio=torch.from_numpy(ratio))

def apply_mix(waveforms,plan):
 indices=plan['indices'].to(waveforms.device);a=plan['weights'].to(waveforms.device,dtype=waveforms.dtype)
 return (waveforms[indices]*a[:,:,None]).sum(1)

def nearest_distance(query,bank,chunk=512):
 if query.ndim!=2 or bank.ndim!=2 or len(bank)==0 or query.shape[1]!=bank.shape[1]:raise ValueError('Invalid memory bank')
 if bool((query.norm(dim=1)==0).any()) or bool((bank.norm(dim=1)==0).any()):raise ValueError('Zero embedding')
 q=F.normalize(query,dim=1);b=F.normalize(bank.to(query.device),dim=1)
 return torch.cat([(1-q[k:k+chunk]@b.T).min(1).values.clamp_min(0) for k in range(0,len(q),chunk)])
