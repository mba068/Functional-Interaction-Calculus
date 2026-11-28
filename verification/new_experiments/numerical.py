import numpy as np,json
from pathlib import Path
rng=np.random.default_rng(260125);p=Path(__file__).parent
norm=lambda x:np.linalg.norm(x,2)
# Known rank-three word realizations; noisy anchor blocks with stated deterministic norm budgets.
ratios=[];oldrat=[];viol=0;cases=0;orderdiff=[]
for k in range(1000):
 r=3;H=np.eye(r)+rng.normal(0,.15,(r,r));T=rng.normal(0,.35,(3,r,r));b=rng.normal(size=r);C=rng.normal(size=r);Hi=H@T;h=H@b
 def noisy(a,e):
  q=rng.normal(size=a.shape);return a+e*q/norm(q)
 e=.002;hh=noisy(H,e);hi=np.array([noisy(x,e) for x in Hi]);hb=noisy(h,e);hc=noisy(C,e);tt=np.linalg.solve(hh,hi);bb=np.linalg.solve(hh,hb);d=np.linalg.svd(hh,compute_uv=False)[-1]-e
 if d<=0:continue
 delta=np.array([(e+e*norm(x))/d for x in tt]);beta=(e+e*norm(bb))/d
 word=rng.integers(0,3,size=rng.integers(1,9)).tolist();m=len(word);u=[0.]*(m+1);dd=[0.]*(m+1);u[m]=1.;pr=[np.eye(r) for _ in range(m+1)]
 for j in range(m-1,-1,-1):
  i=word[j];pr[j]=tt[i]@pr[j+1];dd[j]=delta[i]*u[j+1]+norm(tt[i])*dd[j+1];u[j]=min(norm(pr[j])+dd[j],(norm(tt[i])+delta[i])*u[j+1])
 pref=np.eye(r);dp=0.;true=np.eye(r);naiveu=1.;naivehat=1.;naived=0.
 for j,i in enumerate(word):
  dp+=norm(pref)*delta[i]*u[j+1];pref=pref@tt[i];true=true@T[i];naiveu*=norm(tt[i])+delta[i];naivehat*=norm(tt[i])
 # conventional telescoping scalar product-norm bound
 naived=naiveu-naivehat
 bound=(e*u[0]+norm(hc)*min(dd[0],dp))*(norm(bb)+beta)+norm(hc@pr[0])*beta
 baseline=(e*naiveu+norm(hc)*naived)*(norm(bb)+beta)+norm(hc)*naivehat*beta
 err=abs(C@true@b-hc@pr[0]@bb);viol+=int(err>bound+1e-10);ratios.append(err/bound);oldrat.append(bound/baseline);cases+=1
 orderdiff.append(norm(T[0]@T[1]-T[1]@T[0]))
# Approximate balance: X1,X2 independent biased signs, deterministic parity Y.  Lower-order Bayes logit risk for X1 alone.
# P(X2=+1)=p, correct conditional distribution known. Its CE is entropy(p), < log 2 whenever p != .5.
balance=[]
for prob in [.5,.55,.6,.7,.8,.9]:
 z=np.log(prob/(1-prob));ce=-prob*np.log(prob)-(1-prob)*np.log(1-prob);balance.append(dict(p=prob,accuracy=prob,ce=ce,improvement=np.log(2)-ce,lower_order_logit=z))
# Simple sequential likelihood ratio test, fixed r and q under H0 and H1.
# Wald/Ville bounds with thresholds A=1/delta,B=beta; no truncation of completed tests, report cap failures.
r=.2;q=.75;delta0=.05;beta0=.1;K=10000;seq=[]
for alt in [False,True]:
 v=np.zeros(K);done=np.zeros(K,bool);accept=np.zeros(K,bool);N=np.zeros(K,int)
 for n in range(1,100001):
  ids=np.flatnonzero(~done)
  if not len(ids):break
  a=rng.random(len(ids))<r;g=rng.random(len(ids))<(q if alt else .5);v[ids]+=a*np.where(g,np.log(2*q),np.log(2*(1-q)));N[ids]=n
  hi=v[ids]>=np.log(1/delta0);lo=v[ids]<=np.log(beta0);accept[ids[hi]]=True;done[ids[hi|lo]]=True
 seq.append(dict(alternative=alt,mean_n=N.mean(),certification=accept.mean(),unfinished=int((~done).sum())))
kl=lambda a,b:a*np.log(a/b)+(1-a)*np.log((1-a)/(1-b));res=dict(word=dict(cases=cases,violations=viol,max_error_ratio=max(ratios),median_bound_ratio=float(np.median(oldrat)),median_commutator=float(np.median(orderdiff))),balance=balance,sequential=dict(r=r,q=q,delta=delta0,beta=beta0,lower_bound=kl(1-beta0,delta0)/(r*kl(q,.5)),results=seq))
(p/'numerical_results.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
