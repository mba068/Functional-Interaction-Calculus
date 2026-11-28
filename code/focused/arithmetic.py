import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import torch as t, numpy as np, json,time
from pathlib import Path
from torch import nn
P=Path(__file__).parent;t.set_num_threads(1)
class Net(nn.Module):
 def __init__(self,p):
  super().__init__();self.emb=nn.Embedding(p,32);self.h=nn.Linear(64,128);self.out=nn.Linear(128,p)
def run(task,kind,seeds,frac=.6,wd=1.,steps=2400):
 p=19 if task=='add' else 18;N=p*p;X=t.cartesian_prod(t.arange(p),t.arange(p));Y=(X[:,0]+X[:,1])%19 if task=='add' else (X[:,0]+1)*(X[:,1]+1)%19-1
 B=len(seeds);n=int(N*frac);nc=72 if p==19 else 65;tr=[];ca=[];te=[];pars=[]
 for seed in seeds:
  t.manual_seed(seed);perm=t.randperm(N);tr.append(perm[:n]);ca.append(perm[n:n+nc]);te.append(perm[n+nc:]);pars.append(list(Net(p).parameters()))
 tr,ca,te=map(t.stack,(tr,ca,te));E,H,h,W,w=[t.stack([ps[i].detach() for ps in pars]).requires_grad_() for i in range(5)];opt=t.optim.AdamW([E,H,h,W,w],lr=.01,weight_decay=wd)
 D=t.cat([nn.functional.one_hot(X[:,0],p),nn.functional.one_hot(X[:,1],p)],1).double();d=D[tr];pinv=t.linalg.pinv(d).float();Dte=D[te].float();Dca=D[ca].float();d=d.float();bt=t.arange(B)[:,None,None];assert t.linalg.matrix_rank(d).min()==2*p-1
 def f(idx):
  q=X[idx];a=E[bt,q].flatten(2);u=a@H.transpose(1,2)+h[:,None,:];u=u.relu() if kind=='relu' else u.square();return u@W.transpose(1,2)+w[:,None,:]
 def acc(z,idx):
  y=Y[idx];m=z.gather(-1,y[:,:,None]).squeeze(-1);o=z.scatter(-1,y[:,:,None],-t.inf).max(-1).values;return (m>o).float().mean(1)
 row=d[:,:,:p];col=d[:,:,p:];rweights=row.transpose(1,2)/row.sum(1).clamp_min(1)[:,:,None];cweights=col.transpose(1,2)/col.sum(1).clamp_min(1)[:,:,None];rows=[]
 for step in range(steps+1):
  if step%120==0 or step==steps:
   with t.no_grad():
    ztr=f(tr);zcal=f(ca);coef=pinv@ztr;nc0=Dca@coef;g=ztr.mean(1,keepdim=True);rc=Dca[:,:,:p]@(rweights@ztr);cc=Dca[:,:,p:]@(cweights@ztr)
    al=t.linspace(0,1,21);calacc=t.stack([acc(zcal-a*nc0,ca) for a in al]);ix=calacc.argmax(0);alpha=al[ix][:,None,None]
    calcontrols=t.stack([acc(zcal,ca),acc(zcal-g,ca),acc(zcal-rc,ca),acc(zcal-cc,ca),acc(zcal-rc-cc+g,ca)]);ic=calcontrols.argmax(0)
    z=f(te);nt=Dte@coef;r=Dte[:,:,:p]@(rweights@ztr);c=Dte[:,:,p:]@(cweights@ztr)
    testcontrols=t.stack([acc(z,te),acc(z-g,te),acc(z-r,te),acc(z-c,te),acc(z-r-c+g,te)])
    allidx=t.arange(N)[None,:].expand(B,N);raw=f(allidx).reshape(B,p,p,p);zg=raw-raw.mean(2,keepdim=True)-raw.mean(1,keepdim=True)+raw.mean((1,2),keepdim=True);zt=zg.reshape(B,N,p).gather(1,te[:,:,None].expand(-1,-1,p))
    perm=np.arange(p) if task=='add' else np.array([pow(2,i,19)-1 for i in range(18)]);inv=np.argsort(perm);assert len(set(perm))==p
    F=t.fft.fft2(raw[:,perm][:,:,perm],dim=(1,2));Fa=F.clone();Fa[:,0]=0;Fa[:,:,0]=0;ff=t.fft.ifft2(Fa,dim=(1,2)).real[:,inv][:,:,inv];assert (ff-zg).abs().max()<1e-3
    EF=t.fft.fft(E[:,perm],dim=1).abs().square().sum(-1);freq=list(range(1,p//2+1));en=t.stack([EF[:,k]+(EF[:,p-k] if 2*k!=p else 0) for k in freq],1);rank=en.argsort(descending=True)
    vals=[];Ks=[1,2,3,5,len(freq)]
    for K in Ks:
     masks=t.zeros(B,p,dtype=t.bool);masks[:,0]=True
     for b in range(B):
      for k in rank[b,:K].tolist():
       k=freq[k];masks[b,k]=True;masks[b,p-k]=True
     zz=t.fft.ifft2(F*masks[:,:,None,None]*masks[:,None,:,None],dim=(1,2)).real[:,inv][:,:,inv].reshape(B,N,p);vals.append(zz)
    gather=lambda a,i:a.reshape(B,N,p).gather(1,i[:,:,None].expand(-1,-1,p))
    ix=t.stack([acc(gather(v,ca),ca) for v in vals]).argmax(0);four=t.stack([acc(gather(v,te),te) for v in vals])[ix,t.arange(B)]
    orb=t.zeros(B,p,p);orb.index_add_(1,Y,raw.reshape(B,N,p));orb/=p;go=orb[:,Y]
    otr=t.zeros(B,p,p);count=t.zeros(B,p)
    for b in range(B):
     otr[b].index_add_(0,Y[tr[b]],ztr[b]);count[b].index_add_(0,Y[tr[b]],t.ones(n))
    otr/=count.clamp_min(1)[:,:,None];grouptr=otr.gather(1,Y[te][:,:,None].expand(-1,-1,p))
    extra=dict(fourier_selected=four,fourier_axes=acc(gather(ff,te),te),group_full=acc(gather(go,te),te),group_train=acc(grouptr,te),selected_K=t.tensor(Ks)[ix])
    vals=dict(factual=acc(z,te),grand=testcontrols[1],row=testcontrols[2],col=testcontrols[3],naive_double=testcontrols[4],selected_control=testcontrols[ic,t.arange(B)],inductive=acc(z-nt,te),calibrated=acc(z-alpha*nt,te),transductive=acc(zt,te),alpha=alpha.flatten(),**extra)
    for i,s in enumerate(seeds):rows.append(dict(task=task,kind=kind,seed=s,step=step,frac=frac,wd=wd,**{k:float(v[i]) for k,v in vals.items()}))
  if step<steps:
   opt.zero_grad();z=f(tr);loss=nn.functional.cross_entropy(z.reshape(-1,p),Y[tr].reshape(-1),reduction='sum')/n;loss.backward();opt.step()
 return rows
if __name__=='__main__':
 import sys
 task=sys.argv[1];rows=[]
 for batch in range(2):
  rows+=run(task,'relu',list(range(4200+batch*5,4205+batch*5)));(P/f'arithmetic_{task}.json').write_text(json.dumps(rows));print(task,batch,flush=True)
