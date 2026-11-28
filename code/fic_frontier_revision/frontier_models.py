import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import torch as t, numpy as np, json
from torch import nn
from pathlib import Path
from scipy.special import logsumexp
P=Path(__file__).parent;t.set_num_threads(1)
def diagnostic(z,y):
 z=z.astype(np.float64);z-=z.mean(-1,keepdims=True);c=z.shape[-1];q=np.eye(c)[y]-1/c;H=z-z.mean(1,keepdims=True)-z.mean(2,keepdims=True)+z.mean((1,2),keepdims=True)
 def calc(v):
  r=np.sqrt(np.mean(np.sum(H*H,axis=-1),axis=(1,2)));s=r*np.sqrt(1-1/c);a=np.mean(np.sum(q*v,axis=-1),axis=(1,2));zz=r[:,None,None,None]*q/np.sqrt(1-1/c);lpstar=zz-logsumexp(zz,axis=-1,keepdims=True);pstar=np.exp(lpstar);logp=v-logsumexp(v,axis=-1,keepdims=True);kl=np.mean(np.sum(pstar*(lpstar-logp),axis=-1),axis=(1,2));F=np.logaddexp(0,np.log(c-1)-np.sqrt(c/(c-1))*r);e=np.exp(-np.sqrt(c/(c-1))*r);k=c*e/(1+(c-1)*e);align=k*(s-a);loss=-np.mean(np.sum((q+1/c)*logp,axis=-1),axis=(1,2));gap=loss-F
  assert np.min(gap)>-1e-9 and np.max(np.abs(gap-kl-align))<1e-9
  return dict(r=r,loss=loss,frontier=F,gap=gap,kl=kl,alignment=align,accuracy=np.mean(np.argmax(v,axis=-1)==y,axis=(1,2)),cosine=a/np.maximum(s,1e-30))
 return calc(z),calc(H)
def run(task,kind,seeds):
 p=19 if task=='add' else 18;N=p*p;X=t.cartesian_prod(t.arange(p),t.arange(p));Y=(X[:,0]+X[:,1])%19 if task=='add' else (X[:,0]+1)*(X[:,1]+1)%19-1;B=len(seeds);n=int(.6*N);tr=[];pars=[]
 for seed in seeds:
  t.manual_seed(seed);tr.append(t.randperm(N)[:n]);pars.append([nn.Embedding(p,32).weight,*nn.Linear(64,128).parameters(),*nn.Linear(128,p).parameters()])
 tr=t.stack(tr);E,H,h,W,w=[t.stack([ps[i].detach() for ps in pars]).requires_grad_() for i in range(5)];opt=t.optim.AdamW([E,H,h,W,w],lr=.01,weight_decay=1.);bt=t.arange(B)[:,None,None]
 def f(idx):
  a=E[bt,X[idx]].flatten(2);v=a@H.transpose(1,2)+h[:,None,:];v=v.relu() if kind=='relu' else v.square();return v@W.transpose(1,2)+w[:,None,:]
 rows=[];allidx=t.arange(N)[None,:].expand(B,N)
 for step in range(2401):
  if step%120==0:
   with t.no_grad():
    raw=f(allidx).numpy().reshape(B,p,p,p);a,b=diagnostic(raw,Y.numpy().reshape(p,p));
    for i,seed in enumerate(seeds):rows.append(dict(task=task,kind=kind,seed=seed,step=step,**{k:float(v[i]) for k,v in a.items()},**{'projected_'+k:float(v[i]) for k,v in b.items()}))
  if step<2400:
   opt.zero_grad();loss=nn.functional.cross_entropy(f(tr).reshape(-1,p),Y[tr].reshape(-1),reduction='sum')/n;loss.backward();opt.step()
 return rows
if __name__=='__main__':
 import sys
 task,kind=sys.argv[1:3];rows=run(task,kind,list(range(6500,6510)));(P/f'{task}_{kind}.json').write_text(json.dumps(rows));print(task,kind,len(rows),flush=True)
