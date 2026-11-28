from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(7,3.1),sharey=True)
for ax,task,title in zip(axes,['add','mul'],['Addition','Multiplication']):
 r=json.loads((P/f'{task}_fixed.json').read_text());steps=[0,1200,2400]
 for key,style,label in [('ordinary','o-','Ordinary'),('projection','s--','Orthogonal projection'),('opt_upper','D-.','Fixed-component optimum'),('frontier','^:','Norm-only frontier')]:
  v=[np.mean([x[key] for x in r if x['step']==s]) for s in steps];ax.plot(steps,v,style,color='black',lw=1.2,ms=4,label=label,mfc='white')
 ax.set_yscale('log');ax.set_title(title);ax.set_xticks(steps);ax.set_xlabel('Optimizer step');ax.grid(axis='y',alpha=.13)
axes[0].set_ylabel('Mean cross-entropy (nats)');handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=9);fig.tight_layout(rect=(0,.17,1,1));fig.savefig(P/'fixed_budget.png',dpi=300,bbox_inches='tight')
