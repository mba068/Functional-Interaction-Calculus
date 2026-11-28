import json, pathlib, itertools, numpy as np, hashlib
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize
P=pathlib.Path(__file__).resolve().parent
root=P.parent
j=json.loads((root/'FIC_final_arc_results.json').read_text()); nb=json.loads((root/'FIC_Final_ARC_Colab.ipynb').read_text()); C=4
exec(''.join(nb['cells'][4]['source']))
rows=[];maxerr=0.; maxidentity=0.; maxvar=0.
for key,r in j['runs'].items():
 cy=np.array(r['cal_labels']);ty=np.array(r['test_labels']);assert len(cy)==128 and len(ty)==256 and not set(r['cal_ids'])&set(r['test_ids']);
 for typ in ['letter']+(['content_mean','content_sum'] if r['content_status']=='complete' else []):
  field='letter_logits' if typ=='letter' else 'content_order_'+typ.split('_')[1]
  cal=np.array(r['cal_'+field]);test=np.array(r['test_'+field]);a=center(align(test));h=a.mean(1);bias=fit_orbit_bias(cal);b=align(np.broadcast_to(bias,test.shape));d=diag(test,ty);saved=r[typ];
  for k,v in d.items():
   if v is not None:maxerr=max(maxerr,abs(v-saved['test_diagnostic'][k]));
  row=dict(model=r['model'].split('/')[-1],step=r['step'],task=r['task'],kind=typ,**d,transfer=saved['validation_to_test_R']['error'],calibration_R=saved['validation_to_test_R']['prediction'])
  for k in (1,2):
   for prefix,x in [('plain',a),('FIC_reference',a-b)]:
    name=f'{prefix}_{k}_order';z=subsets(x,k);loss,acc=metrics(z,ty);ol,_=metrics(h,ty);e=(loss-ol).mean();mse=np.mean((z-h[:,None,:])**2);variance=(4-k)/(k*3)*np.mean((x-h[:,None,:])**2);maxvar=max(maxvar,abs(mse-variance));maxerr=max(maxerr,abs(e-saved['inductive_orbit_estimates'][name]['mean_excess']),abs(np.sqrt(mse)-saved['inductive_orbit_estimates'][name]['score_RMSE']));row[name]=float(e);row[name+'_rmse']=float(np.sqrt(mse));
   contrast=saved['direct_paired_comparisons'][f'FIC_reference_{k}_order vs plain_{k}_order'];row[f'ci{k}']=contrast['loss_reduction_ci'];t=saved['direct_paired_comparisons'][f'FIC_reference_{k}_order_temperature vs plain_{k}_order_temperature'];row[f'temp{k}']=t['loss_reduction'];row[f'temp_ci{k}']=t['loss_reduction_ci'];
  row['methods']={k:{m:v[m] for m in ['loss','accuracy']} for k,v in saved['methods'].items()};row['selected_baseline']=saved['calibration_selected_nonFIC_loss_baseline'];rows.append(row)
assert maxerr<1e-8 and maxvar<1e-12
base=[r for r in rows if r['model']=='pythia-160m' and r['kind']=='letter'];print('audit',len(rows),maxerr,maxvar);print('transfer',np.mean([abs(r['transfer']) for r in base]));
for k in [1,2]:
 for pref in ['plain','FIC_reference']:
  print(k,pref,np.mean([r[f'{pref}_{k}_order'] for r in base]),np.sqrt(np.mean([r[f'{pref}_{k}_order_rmse']**2 for r in base])))
 print('temp',np.mean([r[f'temp{k}'] for r in base]),sum(r[f'temp_ci{k}'][0]>0 for r in base),sum(r[f'temp_ci{k}'][1]<0 for r in base))
for r in rows:
 if r['model']=='pythia-160m' and r['kind']!='letter':print(r['task'],r['kind'],[round(r[k],5) for k in ['ordinary_loss','R_h','frontier','removable','remaining','plain_1_order','FIC_reference_1_order','plain_2_order','FIC_reference_2_order']],[(k,round(v['loss'],4),round(v['accuracy']*100,2)) for k,v in r['methods'].items() if k in ['four_logit_average','question_only_mean','question_only_sum','question_only_mean_temperature','question_only_sum_temperature','four_probability_average']]);
(P/'arc_audit.json').write_text(json.dumps(dict(max_metric_error=maxerr,max_variance_error=maxvar,rows=rows),indent=2))
