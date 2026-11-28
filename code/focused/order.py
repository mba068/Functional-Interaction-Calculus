import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,torch as t,json,itertools
from torch import nn
from pathlib import Path
t.set_num_threads(1);P=Path(__file__).parent
# Learn finite state transition operators only from one-step supervision; test unseen two-step words.
# Random permutations are constructed per seed, not arithmetic group labels or task-aware filtering.
rows=[]
for seed in range(6100,6120):
 rng=np.random.default_rng(seed);t.manual_seed(seed);p=8;k=5;ops=np.stack([rng.permutation(p) for _ in range(k)]);eye=t.eye(p);T=nn.Parameter(t.randn(k,p,p)*.1);opt=t.optim.AdamW([T],lr=.08,weight_decay=.01)
 for step in range(200):
  loss=nn.functional.cross_entropy(T.reshape(-1,p),t.tensor(ops).reshape(-1));opt.zero_grad();loss.backward();opt.step()
 M=T.detach().softmax(-1).numpy();A=[];B=[];C=[];D=[];n=0;div=0;err=[];cc=[];low=[]
 for x,a,b in itertools.product(range(p),range(k),range(k)):
  if a>=b:continue
  xa=ops[b,ops[a,x]];xb=ops[a,ops[b,x]]
  p1=M[a,x]@M[b];p2=M[b,x]@M[a];avg=(p1+p2)/2
  # strict accuracy, ties treated as incorrect
  correct=lambda v,y:float(v[y]>max(np.delete(v,y)))
  A.extend([correct(p1,xa),correct(p2,xb)]);B.extend([correct(avg,xa),correct(avg,xb)]);C.append(1. if xa==xb else .5)
  if xa!=xb:
   div+=1
   # Restrict to two known candidate terminal states (evaluation diagnostic).
   # The antisymmetric contrast of the candidate log probability gap is exactly the two-order group projection.
   g1=np.log(p1[xa])-np.log(p1[xb]);g2=np.log(p2[xa])-np.log(p2[xb]);cc.extend([g1>0,g2<0]);D.extend([correct(p1,xa),correct(p2,xb)])
   err.append(np.linalg.norm((p1-p2)-((M[a,x]@M[b]-M[a,x]-M[b,x]+eye[x].numpy())-(M[b,x]@M[a]-M[a,x]-M[b,x]+eye[x].numpy()))))
  n+=1
 rows.append(dict(seed=seed,permutations=ops.tolist(),single_step_accuracy=float((M.argmax(-1)==ops).mean()),n_orbits=n,discordant=div,ordered=float(np.mean(A)),order_average=float(np.mean(B)),order_blind_oracle=float(np.mean(C)),ordered_discordant=float(np.mean(D)),candidate_accuracy=float(np.mean(cc)),max_contrast_identity_error=float(max(err))))
(P/'order.json').write_text(json.dumps(rows,indent=2));print('done',len(rows))
