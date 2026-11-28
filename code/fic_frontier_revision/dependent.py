import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'fic_focused'))
from vision import X,y,Net,sample,train_test_split,t,np,nn
import json
P=Path(__file__).parent

def run(seed,skew):
 rng=np.random.default_rng(seed);t.manual_seed(seed);tr,tmp=train_test_split(np.arange(len(y)),test_size=.4,random_state=seed,stratify=y);ca,te=train_test_split(tmp,test_size=.5,random_state=seed,stratify=y[tmp]);pools=lambda s:[s[y[s]==k] for k in range(10)];pt,pc,pe=map(pools,(tr,ca,te));m=Net();opt=t.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
 for step in range(500):
  i,j,l=sample(rng,pt,256,skew);z=m(X[i],X[j]);loss=nn.functional.binary_cross_entropy_with_logits(z,t.tensor(l,dtype=t.float32));opt.zero_grad();loss.backward();opt.step()
 ref=np.concatenate([rng.choice(p,10,replace=False) for p in pt]);k=len(ref);a=np.repeat(ref,k);b=np.tile(ref,k);lab=(y[a]==y[b]);a_half=y[a]>=5
 # P(Y=1)=1/2, class of first image conditional on Y either uniform or skewed as specified by sample().
 wa=np.where(a_half==~lab,.85,.15)/5 if skew else np.full(k*k,.1)
 w=.5*wa*np.where(lab,1.,1/9)/100;w/=w.sum();u=np.full(k*k,1/(k*k))
 design=lambda i,j:np.column_stack([np.ones(len(i)),X[i].numpy(),X[j].numpy()]).astype(float)
 def solve(D,z,w):
  return np.linalg.pinv(D.T@(w[:,None]*D),rcond=1e-10)@(D.T@(w*z))
 with t.no_grad():
  z=m(X[a],X[b]).numpy().astype(float);D=design(a,b);fits={};checks={}
  for key,weights in [('product',u),('dependent',w)]:
   coef=solve(D,z,weights);fits[key]=coef;checks[key]={'orthogonality':float(np.max(np.abs(D.T@(weights*(z-D@coef))))),'weighted_residual_mse':float(np.sum(w*(z-D@coef)**2))}
  # Exact saturated finite-bank diagnostic on both weighting schemes.
  E=np.eye(k);S=np.concatenate([np.repeat(E,k,axis=0),np.tile(E,(k,1))],axis=1)
  for key,weights in [('product',u),('dependent',w)]:
   e=z-S@solve(S,z,weights);checks[key].update(saturated_orthogonality=float(np.max(np.abs(S.T@(weights*e)))),saturated_joint_mse=float(np.sum(w*e**2)))
  def ev(p):
   i,j,l=sample(rng,p,2000,skew);z=m(X[i],X[j]).numpy();s=m(X[j],X[i]).numpy();D=design(i,j);R=design(j,i);v={'ordinary':(z,np.zeros(len(z))),'swap':((z+s)/2,np.zeros(len(z)))}
   for key,c in fits.items():
    v[key]=(z,D@c);v['swap_'+key]=((z+s)/2,(D@c+R@c)/2)
   return v,l
  cv,cy=ev(pc);tv,ty=ev(pe);metrics={}
  for key,(v,n) in cv.items():
   tvv,tn=tv[key];best=(-1,None,None)
   for alpha in ([0.] if key in ['ordinary','swap'] else [0.,.25,.5,.75,1.]):
    s=v-alpha*n;qs=np.unique(np.r_[0,np.quantile(s,np.linspace(0,1,101))]);acc=np.mean((s[:,None]>qs)==cy[:,None],axis=0);ix=acc.argmax()
    if acc[ix]>best[0]:best=(float(acc[ix]),alpha,float(qs[ix]))
   _,alpha,q=best;metrics[key]={'acc':float(np.mean((tvv-alpha*tn>q)==ty)),'alpha':alpha,'threshold':q,'full_zero_threshold':float(np.mean((tvv-tn>0)==ty))}
 return dict(seed=seed,skew=skew,n_reference=k,reference_queries=k*k,checks=checks,metrics=metrics)
if __name__=='__main__':
 skew=bool(int(sys.argv[1]));rows=[]
 for seed in range(7600,7610):
  rows.append(run(seed,skew));(P/f'dependent_{int(skew)}.json').write_text(json.dumps(rows,indent=2));print(skew,seed,flush=True)
