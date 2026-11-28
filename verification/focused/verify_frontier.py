import numpy as np,json
from scipy.special import logsumexp
from pathlib import Path
p=Path(__file__).parent;rng=np.random.default_rng(7401);minimum=np.inf;max_equal=0.;count=0
for c in [2,3,5,11,19]:
 y=(np.arange(c)[:,None]+np.arange(c)[None,:])%c;q=np.eye(c)[y]-1/c
 for j in range(1000):
  z=rng.normal(size=(c,c,c))*rng.uniform(.01,10);z-=z.mean(-1,keepdims=True)
  h=z-z.mean(0,keepdims=True)-z.mean(1,keepdims=True)+z.mean((0,1),keepdims=True)
  r=np.sqrt(np.mean(np.sum(h*h,-1)));L=np.mean(logsumexp(z,-1)-np.take_along_axis(z,y[:,:,None],-1).squeeze(-1));b=np.logaddexp(0,np.log(c-1)-np.sqrt(c/(c-1))*r);minimum=min(minimum,L-b);count+=1
 for r in np.linspace(0,12,101):
  z=r*q/np.sqrt(1-1/c);L=np.mean(logsumexp(z,-1)-np.take_along_axis(z,y[:,:,None],-1).squeeze(-1));b=np.logaddexp(0,np.log(c-1)-np.sqrt(c/(c-1))*r);max_equal=max(max_equal,abs(L-b))
assert minimum>=-1e-10 and max_equal<1e-10
(p/'frontier.json').write_text(json.dumps(dict(trials=count,min_slack=minimum,equality_checks=505,max_equality_error=max_equal),indent=2))
print((p/'frontier.json').read_text())
