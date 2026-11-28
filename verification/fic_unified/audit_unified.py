import json,itertools,math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
P=Path(__file__).resolve().parent
root=P.parent
rng=np.random.default_rng(20261125)
# Verify exact order-budget dual and gain bound on disjoint random orthonormal response blocks.
maxdual=0.; mingain=1.; maxgain=0.; cases=0
for c in (2,3,4):
 for trial in range(50):
  n=5; Q=np.eye(c)[rng.integers(c,size=n)]; y=Q.argmax(1); z0=rng.normal(size=(n,c));z0-=z0.mean(1,keepdims=True)
  A=rng.normal(size=(n*c,4)).reshape(n,c,4); A-=A.mean(1,keepdims=True); A=np.linalg.qr(A.reshape(n*c,4))[0].reshape(n,c,4)*np.sqrt(n)
  budget=rng.uniform(.1,2,size=4)
  def f(t):
   z=z0+np.einsum('nci,i->nc',A[:,:,:len(t)],t);p=softmax(z,axis=1);l=np.mean(logsumexp(z,axis=1)-z[np.arange(n),y]);g=np.einsum('nc,nci->i',p-Q,A[:,:,:len(t)])/n
   return l,g
  old=minimize(f,np.zeros(3),jac=True,bounds=[(-x,x) for x in budget[:3]],method='L-BFGS-B',options={'gtol':1e-12,'ftol':1e-15,'maxiter':500});new=minimize(f,np.r_[old.x,0],jac=True,bounds=[(-x,x) for x in budget],method='L-BFGS-B',options={'gtol':1e-12,'ftol':1e-15,'maxiter':500});
  z=z0+np.einsum('nci,i->nc',A[:,:,:3],old.x);p=softmax(z,axis=1);g=np.einsum('nc,nci->i',p-Q,A)/n;dual=np.mean(-np.sum(p*np.log(p),axis=1)+np.sum((p-Q)*z0,axis=1))-np.sum(budget[:3]*abs(g[:3]));maxdual=max(maxdual,abs(dual-old.fun));t=min(budget[3],2*abs(g[3]));gain=old.fun-new.fun;mingain=min(mingain,gain-(abs(g[3])*t-t*t/4));maxgain=max(maxgain,gain-budget[3]*abs(g[3]));cases+=1
assert maxdual<1e-6 and mingain>-1e-8 and maxgain<1e-8
# Exact rank-delay constructions via singular value rank.
for d in range(1,13):
 for offset in (0,1):
  i=np.arange(d+2);H=(i[:,None]+i[None,:]);H=(H%d==0).astype(float) if offset==0 else (H==d).astype(float);assert np.linalg.matrix_rank(H)==d+offset
# Exhaustive subsets of random orbit vectors: exact completion boundary, observed score containment, and sharp two-sided witness.
maxenergy=0.;maxcontain=0.;subs=0
for m in (2,3,4,5,6):
 for c in (2,3,4):
  for trial in range(10):
   x=rng.normal(size=(m,c));x-=x.mean(1,keepdims=True);h=x.mean(0);sig2=np.mean(np.sum((x-h)**2,1));v=rng.normal(size=c);v-=v.mean();v/=np.linalg.norm(v)
   for k in range(1,m):
    for S in itertools.combinations(range(m),k):
     a=x[list(S)];bar=a.mean(0);s2=np.sum((a-bar)**2)/m;rho=np.sqrt(max(0,(m-k)/k*(sig2-s2)));maxcontain=max(maxcontain,np.linalg.norm(h-bar)-rho);subs+=1
     for sign in (-1,1):
      hh=bar+sign*rho*v;completion=np.vstack([a,np.tile((m*hh-k*bar)/(m-k),(m-k,1))]);maxenergy=max(maxenergy,abs(np.mean(np.sum((completion-hh)**2,1))-sig2));assert np.linalg.norm(completion.mean(0)-hh)<1e-12
assert maxenergy<1e-11 and maxcontain<1e-11
# Re-analysis of real ARC scores, with reference bias fitted only on calibration items.
j=json.load(open(root/'FIC_final_arc_results.json'));perm=np.array([np.roll(np.arange(4),-r) for r in range(4)]);inv=np.argsort(perm,axis=1)
def center(x):return x-x.mean(-1,keepdims=True)
def align(x):return np.take_along_axis(x,np.broadcast_to(inv,x.shape),axis=-1)
rows=[];max_oracle_violation=0.;maxvar=0.
for name,r in j['runs'].items():
 if 'pythia-160m' not in name:continue
 cal=np.asarray(r['cal_letter_logits']);test=np.asarray(r['test_letter_logits']);cy=np.asarray(r['cal_labels']);ty=np.asarray(r['test_labels']);a=center(align(cal));z=center(align(test));h=z.mean(1);d=a-a.mean(1,keepdims=True);b=center(np.take_along_axis(d,np.broadcast_to(perm,d.shape),axis=-1).mean((0,1)));bc=align(np.broadcast_to(b,cal.shape));bt=align(np.broadcast_to(b,test.shape));assert np.max(abs(bt.mean(1)))<1e-12
 for kind,ca,te in [('plain',a,z),('reference',a-bc,z-bt)]:
  s_cal=np.mean(np.sum((ca-ca.mean(1,keepdims=True))**2,axis=-1),axis=1);s_test=np.mean(np.sum((te-h[:,None,:])**2,axis=-1),axis=1);sig2=float(s_cal.max());p=softmax(h,axis=1);true_dec=h.argmax(1);truth_loss=logsumexp(h,axis=1)-h[np.arange(len(h)),ty]
  for k in (1,2,3):
   out=[]
   for S in itertools.combinations(range(4),k):
    aobs=te[:,S,:];bar=aobs.mean(1);s_obs=np.sum((aobs-bar[:,None,:])**2,axis=(1,2))/4;oracle=np.sqrt(np.maximum(0,(4-k)/k*(s_test-s_obs)));err=np.linalg.norm(bar-h,axis=1);max_oracle_violation=max(max_oracle_violation,float(np.max(err-oracle)));rad=np.sqrt(np.maximum(0,(4-k)/k*(sig2-s_obs)));feas=s_obs<=sig2+1e-12;covered=feas&(err<=rad+1e-12);top=bar.argmax(1);srt=np.sort(bar,axis=1);cert=feas&((srt[:,-1]-srt[:,-2])>np.sqrt(2)*rad);correct=(top==true_dec);loss=logsumexp(bar,axis=1)-bar[np.arange(len(h)),ty];riskcovered=feas&(abs(loss-truth_loss)<=np.sqrt(2)*rad+1e-12);out.append([covered.mean(),riskcovered.mean(),cert.mean(),(cert&~correct).mean(),rad[feas].mean() if feas.any() else 0,feas.mean(),np.mean(err**2)])
   vals=np.mean(out,axis=0);var=(4-k)/(k*3)*s_test.mean();maxvar=max(maxvar,abs(vals[-1]-var));rows.append(dict(task=r['task'],step=r['step'],kind=kind,k=k,sigma=float(np.sqrt(sig2)),energy_covered=float((s_test<=sig2+1e-12).mean()),score_coverage=float(vals[0]),loss_coverage=float(vals[1]),certified_fraction=float(vals[2]),incorrect_certified_fraction=float(vals[3]),mean_radius_feasible=float(vals[4]),feasible_fraction=float(vals[5]),mse=float(vals[6])))
assert maxvar<1e-10 and max_oracle_violation<1e-10
agg=[]
for k in (1,2,3):
 for kind in ('plain','reference'):
  subset=[x for x in rows if x['kind']==kind and x['k']==k];agg.append(dict(k=k,kind=kind,**{v:float(np.mean([x[v] for x in subset])) for v in ['sigma','energy_covered','score_coverage','loss_coverage','certified_fraction','incorrect_certified_fraction','mean_radius_feasible','feasible_fraction','mse']}))
report=dict(order_cases=cases,max_dual_error=maxdual,min_gain_minus_lower=mingain,max_gain_minus_upper=maxgain,rank_cases=24,synthetic_orbit_subsets=subs,max_boundary_energy_error=maxenergy,max_synthetic_ball_violation=maxcontain,max_ARC_oracle_ball_violation=max_oracle_violation,max_ARC_variance_error=maxvar,aggregate=agg,rows=rows)
(P/'unified_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
