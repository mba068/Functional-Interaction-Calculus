import json,numpy as np
from pathlib import Path
from scipy.stats import t
P=Path(__file__).parent
rows=sum([json.loads(f.read_text()) for f in sorted(P.glob('*_relu.json'))+sorted(P.glob('*_quadratic.json'))],[])
assert len(rows)==95*61
methods=['factual','grand','row','col','naive_double','selected_control','inductive','calibrated','transductive']
def ci(x,level=.95):
 x=np.array(x);c=t.ppf((1+level)/2,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));return [float(x.mean()),float(x.mean()-c),float(x.mean()+c)]
def group(q):
 runs=[sorted([x for x in q if x['seed']==s],key=lambda x:x['step']) for s in sorted(set(x['seed'] for x in q))];end=[r[-1] for r in runs];v={m:np.array([x[m] for x in end]) for m in methods};cross={}
 for m in ['factual','inductive','naive_double','transductive']:
  times=[]
  for r in runs:
   hit=next((a['step'] for a,b in zip(r,r[1:]) if a[m]>=.8 and b[m]>=.8),None);times.append(hit)
  cross[m]=dict(n=sum(x is not None for x in times),rmst=np.mean([2400 if x is None else x for x in times]),times=times)
 rt=lambda m:np.array([2400 if x is None else x for x in cross[m]['times']]);return dict(n=len(end),mean={k:float(x.mean()) for k,x in v.items()},gain_vs_factual=ci(100*(v['inductive']-v['factual']),.9875),gain_vs_double=ci(100*(v['inductive']-v['naive_double']),.9875),gain_vs_selected=ci(100*(v['inductive']-v['selected_control']),.9875),cross=cross,rmst_lead=ci(rt('factual')-rt('inductive'),.9875))
main={};abl={}
for task in ['add','mul']:
 for kind in ['relu','quadratic']:
  main[task+'_'+kind]=group([x for x in rows if x['task']==task and x['kind']==kind and x['frac']==.6 and x['wd']==1])
for frac in [.4,.6]:
 for wd in [.2,1.]:
  abl[f'{frac}_{wd}']=group([x for x in rows if x['task']=='add' and x['kind']=='relu' and x['seed']<3005 and x['frac']==frac and x['wd']==wd])
res=dict(n_runs=95,n_checkpoints=len(rows),main=main,ablation=abl);(P/'summary.json').write_text(json.dumps(res,indent=2))
for k,x in main.items():print(k, {m:round(100*v,2) for m,v in x['mean'].items()},'gain',x['gain_vs_factual'],'double',x['gain_vs_double'],'sel',x['gain_vs_selected'],'cross',[(m,z['n'],z['rmst']) for m,z in x['cross'].items()],'lead',x['rmst_lead'])
for k,x in abl.items():print('abl',k, {m:round(100*v,2) for m,v in x['mean'].items() if m in ['factual','inductive','naive_double','transductive']})
