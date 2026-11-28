import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import numpy as np, torch as t,json
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from pathlib import Path
P=Path(__file__).parent;t.set_num_threads(1)
x,y=load_digits(return_X_y=True);x=x.astype('float32')/16;y=y.astype('int64');c=10;q=np.sqrt(.9)
def weights(y):return 1/np.bincount(y,minlength=c)[y]/c
def diag(z,y):
 z=z.astype(float);z-=z.mean(-1,keepdims=True);w=weights(y);Q=np.broadcast_to(np.eye(c)[y,None,:]-.1,z.shape);N=np.einsum('n,nsc->sc',w,z);h=z-N[None,:,:];r=np.sqrt(np.einsum('n,nsc,nsc->',w,h,h)/c);a=np.einsum('n,nsc,nsc->',w,Q,h)/c;F=np.logaddexp(0,np.log(9)-r/q);k=c*np.exp(-r/q)/(1+9*np.exp(-r/q));ideal=r*Q/q;lpstar=ideal-logsumexp(ideal,axis=-1,keepdims=True);pstar=np.exp(lpstar)
 def metric(v):
  lp=v-logsumexp(v,axis=-1,keepdims=True);loss=-np.einsum('n,nsc,nsc->',w,Q+.1,lp)/c;kl=np.einsum('n,nsc,nsc->',w,pstar,lpstar-lp)/c;A=k*(r*q-a);gap=loss-F;assert abs(gap-kl-A)<1e-9
  return dict(loss=float(loss),gap=float(gap),kl=float(kl),alignment=float(A),accuracy=float(np.einsum('n,ns->',w,np.argmax(v,-1)==y[:,None])/c))
 return dict(norm=float(r),frontier=float(F),rho=float(a/(r*q)) if r else 0.,ordinary=metric(z),projected=metric(h))
def metrics(g,yy):
 w=weights(yy);lp=g-logsumexp(g,-1,keepdims=True);return dict(loss=float(-np.einsum('n,ns->',w,np.take_along_axis(lp,np.broadcast_to(yy[:,None,None],(*g.shape[:2],1)),axis=-1)[:,:,0])/c),accuracy=float(np.einsum('n,ns->',w,np.argmax(g,-1)==yy[:,None])/c))
def partition_fit(z, w):
 # z[n,style,class]. Class-balanced reference weights are supplied by design.
 bs=[]
 for j in range(c):
  v=z[:,j,:].astype(float)
  def fg(b):
   b=b-b.mean();m=v-b;f=np.dot(w,logsumexp(m,axis=-1));g=-w@softmax(m,axis=-1)+1/c
   return f,g
  opt=minimize(fg,np.zeros(c),jac=True,method='L-BFGS-B',options={'maxiter':200,'gtol':1e-10,'ftol':1e-13})
  b=opt.x-opt.x.mean();assert np.max(abs(fg(b)[1]))<2e-5
  bs.append(b)
 return np.stack(bs)
rows=[]
for seed in range(8800,8808):
 rng=np.random.default_rng(seed);t.manual_seed(seed);tr,te=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=seed);ca,te=train_test_split(te,test_size=.5,stratify=y[te],random_state=seed+1)
 X=t.tensor(x);Y=t.tensor(y);eye=t.eye(c);net=nn.Sequential(nn.Linear(74,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,c));opt=t.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
 def grid(ii):return net(t.cat([X[ii,None,:].expand(-1,c,-1),eye[None,:,:].expand(len(ii),-1,-1)],-1)).detach().numpy()
 for step in range(601):
  if step%100==0:
   with t.no_grad():
    gtr,gca,gte=[grid(ii) for ii in [tr,ca,te]];N=np.einsum('n,nsc->sc',weights(y[tr]),gtr);d=diag(gte,y[te]);methods={'ordinary':gte,'train_reference':gte-N,'style_average':np.broadcast_to(gte.mean(1,keepdims=True),gte.shape)};alpha=min([0,.25,.5,.75,1],key=lambda a:metrics(gca-a*N,y[ca])['loss']);methods['calibrated']=gte-alpha*N
    B=partition_fit(gtr,weights(y[tr]));methods['partition_fit']=gte-B
    # Evaluate the exact loss-difference identity on the class-balanced calibration/test laws.
    def centered_logpartition(v,yy):
     v=v-v.mean(-1,keepdims=True);return float(np.einsum('n,ns->',weights(yy),logsumexp(v,axis=-1))/c)
    def delta(v,u,yy):return (metrics(v,yy)['loss']-metrics(u,yy)['loss'])-(centered_logpartition(v,yy)-centered_logpartition(u,yy))
    assert abs(delta(gte,gte-B,y[te]))<2e-6
    ap=min([0,.25,.5,.75,1],key=lambda a:centered_logpartition(gca-a*B,y[ca]));methods['partition_calibrated']=gte-ap*B
    methods['probability_average']=np.broadcast_to(np.log(np.maximum(softmax(gte,axis=-1).mean(1,keepdims=True),1e-35)),gte.shape)
    temp=min([.25,.5,.75,1,1.25,1.5,2,3,4],key=lambda t0:metrics(gca/t0,y[ca])['loss']);methods['temperature']=gte/temp
    # No held-out labels were used for fitting B or selecting ap; class-balanced calibration weights use class membership by design.
    assert abs(delta(gca,gca-ap*B,y[ca]))<2e-6
    rows.append(dict(seed=seed,step=step,**d,alpha=alpha,partition_alpha=ap,methods={k:metrics(v,y[te]) for k,v in methods.items()}))
  if step<600:
   ii=rng.choice(tr,256);styles=np.where(rng.random(256)<.9,y[ii],rng.integers(0,c,256));v=net(t.cat([X[ii],eye[styles]],-1));loss=nn.functional.cross_entropy(v,Y[ii]);opt.zero_grad();loss.backward();opt.step()
 (P/'digits_results.json').write_text(json.dumps(rows,indent=2));print(seed,flush=True)
fin=[r for r in rows if r['step']==600];print({k:{v:float(np.mean([r['methods'][k][v] for r in fin])) for v in ['loss','accuracy']} for k in fin[0]['methods']});print({k:float(np.mean([r[k] for r in fin])) for k in ['norm','rho','frontier']});print('gap',np.mean([r['ordinary']['gap'] for r in fin]),np.mean([r['projected']['gap'] for r in fin]))
