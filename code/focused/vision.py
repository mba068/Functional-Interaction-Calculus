import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,torch as t,json,sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from pathlib import Path
from torch import nn
t.set_num_threads(1);P=Path(__file__).parent
X,y=load_digits(return_X_y=True);X=t.tensor(X/16,dtype=t.float32);y=np.asarray(y)
# Balanced evaluation: class first uniform; same/different equally likely; different class uniform among other 9.
# Thus each digit identity, and each image conditional on identity, is marginally uninformative.
def sample(rng,pools,n,skew=False):
 lab=rng.integers(0,2,n);a=rng.integers(0,10,n)
 if skew:
  g=rng.random(n)<.85;a=(rng.integers(0,5,n)+5*np.where(g,1-lab,lab))
 b=np.where(lab,a,(a+rng.integers(1,10,n))%10)
 i=np.array([rng.choice(pools[k]) for k in a]);j=np.array([rng.choice(pools[k]) for k in b]);return i,j,lab
class Net(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(128,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,a,b):return self.net(t.cat([a,b],-1)).squeeze(-1)
def run(seed,skew):
 rng=np.random.default_rng(seed);t.manual_seed(seed);tr,tmp=train_test_split(np.arange(len(y)),test_size=.4,random_state=seed,stratify=y);ca,te=train_test_split(tmp,test_size=.5,random_state=seed,stratify=y[tmp]); pools=lambda s:[s[y[s]==k] for k in range(10)];pt,pc,pe=map(pools,(tr,ca,te));m=Net();opt=t.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
 for step in range(500):
  i,j,l=sample(rng,pt,256,skew);z=m(X[i],X[j]);loss=nn.functional.binary_cross_entropy_with_logits(z,t.tensor(l,dtype=t.float32));opt.zero_grad();loss.backward();opt.step()
 # 30 reference images from training only, equal allocation across classes. No calibration/test data fit reference.
 ref=np.concatenate([rng.choice(p,3,replace=False) for p in pt]);bank=X[ref];k=len(ref)
 def pairgrid(a,b):
  return m(a[:,None,:].expand(-1,len(b),-1).reshape(-1,64),b[None,:,:].expand(len(a),-1,-1).reshape(-1,64)).reshape(len(a),len(b))
 with t.no_grad():
  g=pairgrid(bank,bank).mean();
  def evalset(ids,pp):
   # 2000 pairs per independent held-out image split. Reference queries use one test image and training image.
   i,j,l=sample(rng,pp,2000);i2=np.searchsorted(ids,i);j2=np.searchsorted(ids,j);a=X[ids];row=pairgrid(a,bank).mean(1);col=pairgrid(bank,a).mean(0);z=m(X[i],X[j]);swap=m(X[j],X[i]);r=row[i2];c=col[j2];fs=z-r-c+g;rev=swap-row[j2]-col[i2]+g
   vals={'ordinary':z,'swap':(z+swap)/2,'row':z-r,'col':z-c,'interaction':fs,'swap_interaction':(fs+rev)/2,'grand':z-g};return {k:v.numpy() for k,v in vals.items()},l
  cv,cy=evalset(np.sort(ca),pc);tv,ty=evalset(np.sort(te),pe)
  result={};
  for key in cv:
   c=cv[key];v=tv[key];thresholds=np.unique(np.r_[0,np.quantile(c,np.linspace(0,1,101))]);ix=np.argmax([np.mean((c>q)==cy) for q in thresholds]);q=thresholds[ix];result[key]={'accuracy':float(np.mean((v>0)==ty)),'calibrated':float(np.mean((v>q)==ty)),'threshold':float(q)}
  # reference evaluations counted once per split; query cost includes shared bank grid and both directional row/column vectors
  return dict(seed=seed,skew=skew,n_train=len(tr),n_cal=len(ca),n_test=len(te),n_pairs=2000,reference_size=k,reference_queries=int(k*k+2*k*(len(ca)+len(te))),metrics=result)
if __name__=='__main__':
 rows=[]
 for skew in [False,True]:
  for seed in range(5100,5110):
   rows.append(run(seed,skew));(P/'vision.json').write_text(json.dumps(rows,indent=2));print(skew,seed,flush=True)
