import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
import torch as t, numpy as np, json
from torch import nn
from scipy.special import logsumexp,softmax,xlogy
from scipy.optimize import minimize
from pathlib import Path
P=Path(__file__).parent;t.set_num_threads(1)
def center(z):return z-z.mean(-1,keepdims=True)
def low(z):return z.mean(0,keepdims=True)+z.mean(1,keepdims=True)-z.mean((0,1),keepdims=True)
def audit(z,y):
 z=center(z.astype(float));c=z.shape[-1];p=z.shape[0];h=z-low(z);Q=np.eye(c)[y]-1/c;r=np.sqrt(np.mean(np.sum(h*h,-1)));q=np.sqrt(1-1/c);F=np.logaddexp(0,np.log(c-1)-r/q);credit=np.mean(np.sum(Q*h,-1))
 def J(v):return np.mean(logsumexp(v,-1))
 def value(v):return J(v)-credit
 def fn(x):
  b=center(x.reshape(2,p,c));v=h+b[0,:,None,:]+b[1,None,:,:];s=softmax(v,-1);f=J(v);g=np.stack([s.mean(1),s.mean(0)])/p
  return f,center(g).ravel()
 opt=minimize(fn,np.zeros(2*p*c),method='L-BFGS-B',jac=True,options={'maxiter':2000,'ftol':1e-14,'gtol':1e-11,'maxcor':30});b=center(opt.x.reshape(2,p,c));v=h+b[0,:,None,:]+b[1,None,:,:];s=softmax(v,-1)
 d=s-low(s-1/c);m=d.min();eta=max(0.,-m/(1/c-m)) if m<0 else 0.;eta=min(1.,eta+1e-12);d=(1-eta)*d+eta/c
 assert d.min()>=-1e-12 and np.max(abs(d.sum(-1)-1))<1e-10 and np.max(abs(low(d-1/c)))<1e-10
 dual=np.mean(np.sum(d*h-xlogy(d,d),-1))-credit;primal=value(v);assert dual<=primal+1e-10;assert F<=primal+1e-10
 return dict(norm=float(r),frontier=float(F),ordinary=float(value(z)),projection=float(value(h)),opt_upper=float(primal),opt_lower=float(dual),dual_gap=float(primal-dual),removable_lower=float(value(z)-primal),removable_upper=float(value(z)-dual),irreducible_lower=float(max(0,dual-F)),irreducible_upper=float(primal-F),acc_ordinary=float(np.mean(z.argmax(-1)==y)),acc_projection=float(np.mean(h.argmax(-1)==y)),acc_opt=float(np.mean(v.argmax(-1)==y)),iterations=int(opt.nit),optimizer_success=bool(opt.success))
def run(task):
 p=19 if task=='add' else 18;N=p*p;X=t.cartesian_prod(t.arange(p),t.arange(p));Y=(X[:,0]+X[:,1])%19 if task=='add' else (X[:,0]+1)*(X[:,1]+1)%19-1;seeds=list(range(6500,6510));B=len(seeds);n=int(.6*N);tr=[];pars=[]
 for seed in seeds:
  t.manual_seed(seed);tr.append(t.randperm(N)[:n]);pars.append([nn.Embedding(p,32).weight,*nn.Linear(64,128).parameters(),*nn.Linear(128,p).parameters()])
 tr=t.stack(tr);E,H,h,W,w=[t.stack([ps[i].detach() for ps in pars]).requires_grad_() for i in range(5)];opt=t.optim.AdamW([E,H,h,W,w],lr=.01,weight_decay=1.);bt=t.arange(B)[:,None,None];allidx=t.arange(N)[None,:].expand(B,N)
 def f(idx):
  a=E[bt,X[idx]].flatten(2);v=(a@H.transpose(1,2)+h[:,None,:]).relu();return v@W.transpose(1,2)+w[:,None,:]
 rows=[]
 for step in range(2401):
  if step in [0,1200,2400]:
   with t.no_grad():raw=f(allidx).numpy().reshape(B,p,p,p)
   for i,seed in enumerate(seeds): rows.append(dict(task=task,seed=seed,step=step,**audit(raw[i],Y.numpy().reshape(p,p))))
   (P/f'{task}_fixed.json').write_text(json.dumps(rows,indent=2));print(task,step,len(rows),flush=True)
  if step<2400:
   opt.zero_grad();loss=nn.functional.cross_entropy(f(tr).reshape(-1,p),Y[tr].reshape(-1),reduction='sum')/n;loss.backward();opt.step()
if __name__=='__main__':
 import sys
 run(sys.argv[1])
