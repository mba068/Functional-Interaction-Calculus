import numpy as np,json
from pathlib import Path
from scipy.special import expit
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
P=Path(__file__).parent; root=P.parent
# For signed binary margins m in a balanced four-prompt orbit, H signed margin is orbit mean.
def diag(m):
 m=np.asarray(m,dtype=float); mu=m.mean(1); R=np.sqrt(np.mean(mu**2)); L=np.logaddexp(0,-m).mean(); F=np.logaddexp(0,-R); k=2*expit(-R); A=k*(R-mu.mean())/2
 # Bernoulli KL with logits R and m; softplus stable
 K=np.mean(np.logaddexp(0,m)-np.logaddexp(0,R)-expit(R)*(m-R)); G=L-F
 assert abs(G-K-A)<1e-10 and min(K,A,G)>-1e-10
 H=np.broadcast_to(mu[:,None],m.shape); LH=np.logaddexp(0,-H).mean(); assert LH<=L+1e-10
 return dict(n=len(m),loss=float(L),frontier=float(F),gap=float(G),kl=float(K),alignment=float(A),norm=float(R/np.sqrt(2)),rho=float(mu.mean()/R) if R else 0.,projected_loss=float(LH),projected_gap=float(LH-F),accuracy=float((m>0).mean()),projected_accuracy=float((H>0).mean()),gain=float(L-LH))
def get(rows,key):return np.array([r['margins'][key] for r in rows])
configs=[]; features=[]; selection=[]
# Separate original calibration and test rows; do not mix repeated prompts across protocols.
for fn in ['FIC_followup_results','FIC_round3_results']:
 for model in json.load(open(root/(fn+'.json')))['models']:
  for task,t in model['tasks'].items():
   if task=='negative_control':continue
   cal,te=t['calibration_rows'],t['test_rows']; name=model['model']; a=get(cal,'factual'); b=get(te,'factual'); configs.append(dict(model=name,task=task,cal=diag(a),test=diag(b)))
   # all common actions including factual; original logs contain selected strengths only on test.
   keys=['factual']+[f'{k}@{v:g}' for k,v in t['selected_alphas'].items()]; keys=list(dict.fromkeys(keys)); assert all(k in te[0]['margins'] and k in cal[0]['margins'] for k in keys)
   cc={k:diag(get(cal,k)) for k in keys}; tt={k:diag(get(te,k)) for k in keys}
   choices={m:min(keys,key=lambda k:cc[k][m]) for m in ['loss','gap','kl']}; choices['accuracy']=max(keys,key=lambda k:cc[k]['accuracy']); choices['ordinary']='factual'; choices['fic']=f"fic@{t['selected_alphas']['fic']:g}"
   selection.append(dict(model=name,task=task,choices=choices,cal=cc,test=tt))
   # A prospective internal full-strength edit is NOT available for all test rows. Evaluate only active selected FIC edits.
   fkey=choices['fic'];
   if t['selected_alphas']['fic']>0:
    for split,rr in [('cal',cal),('test',te)]:
     mm=get(rr,'factual'); edited=get(rr,fkey)
     for i,(m,e) in enumerate(zip(mm,edited)):
      d=diag(m[None,:]); features.append(dict(model=name,task=task,split=split,baseline=[d['loss'],d['accuracy'],float(m.mean()),float(m.std()),float(m.min()),float(m.max())],extra=[d['norm'],d['gap'],d['kl'],d['alignment'],d['rho']],target=float(np.logaddexp(0,-m).mean()-np.logaddexp(0,-e).mean())))
# First GPT-2 log is an additional diagnostic, not independent of the later same checkpoint.
first=json.load(open(root/'gpt2_ioi_results.json')); first_diag=diag(np.array([x['factual'] for x in first['rows']]))
# leave-one-model-out on previously existing calibration rows, test only held-out rows of unseen model.
forecast=[]
for name in sorted(set(x['model'] for x in features)):
 tr=[x for x in features if x['model']!=name and x['split']=='cal'];te=[x for x in features if x['model']==name and x['split']=='test'];y=np.array([x['target'] for x in tr]); yt=np.array([x['target'] for x in te]);
 d={'model':name,'n_train':len(tr),'n_test':len(te),'constant_mse':float(np.mean((yt-y.mean())**2))}
 for key in ['baseline','augmented']:
  def X(rs):return np.array([x['baseline']+(x['extra'] if key=='augmented' else []) for x in rs]);
  pred=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(X(tr),y).predict(X(te)); d[key+'_mse']=float(np.mean((yt-pred)**2));d[key+'_mae']=float(np.mean(abs(yt-pred)))
 forecast.append(d)
result=dict(configs=configs,first=first_diag,selection=selection,forecast=forecast)
(P/'transformer_results.json').write_text(json.dumps(result,indent=2))
for x in configs:
 d=x['test'];print(x['model'].split('/')[-1],x['task'],d['n'],*[round(d[k],5) for k in ['loss','frontier','gap','kl','alignment','rho','projected_loss','accuracy','projected_accuracy']])
print('selection')
for key in ['ordinary','fic','accuracy','loss','gap','kl']:
 a=[x['test'][x['choices'][key]] for x in selection];print(key,np.mean([x['loss'] for x in a]),np.mean([x['accuracy'] for x in a]),sum(x['choices'][key]!=x['choices']['loss'] for x in selection))
print('forecast',forecast)
