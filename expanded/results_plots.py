"""Rebuild Figures 7 and 8 and tabulate the held-out results of the CZ ablation."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
p=Path(__file__).parent
fig=p.parent/'figures'
fig.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a2afb4','text.color':'#193042','axes.labelcolor':'#193042','xtick.color':'#33465a','ytick.color':'#193042'})
order=['Naive uniform','Corrected uniform','Corrected pooled uniform','Pooled weights only','Single stage weights only','Corrected adaptive','Pooled classical proxy','Single stage classical proxy']
lab=['Uniform, naive','Uniform, corrected','Uniform, pooled','Weights, pooled','Weights, single','Quantum pilot','Classical proxy, pooled','Classical proxy, single']
d=pd.concat([pd.read_csv(p/f'review_coefs_{s}.csv') for s in range(5)])
assert len(d)==12000
t=d.assign(BMI=d.bmi_delta**2,Sex=d.sex_delta**2).groupby(['method','split'])[['BMI','Sex']].mean()
f,axs=plt.subplots(1,2,figsize=(8,3.54),sharey=True,layout='constrained')
for k,(ax,v) in enumerate(zip(axs,['BMI','Sex'])):
 x=t[v].unstack().loc[order];x=x/x.loc[order[2]].mean()
 print(v,x.mean(axis=1).round(3))
 ax.axvline(1,lw=1,color='#6F8189',ls='--')
 for i,vals in enumerate(x.values):
  color='#087464' if i==7 else '#973d15' if i==5 else '#254667'
  ax.plot(vals,i+np.linspace(-.19,.19,5),'o',ms=4,color=color,alpha=.52,mew=0)
  ax.plot(vals.mean(),i,'D',ms=6.5,color=color,mec='white',mew=.7)
 ax.set(yticks=np.arange(8),yticklabels=lab,ylim=(7.55,-.55),xlim=(0,1.52),xticks=[0,.25,.5,.75,1,1.25,1.5])
 ax.tick_params(axis='y',length=0);ax.tick_params(axis='x',labelsize=9)
 ax.set_title(('BMI slope','Sex coefficient')[k],fontsize=11,fontweight='bold')
 ax.grid(axis='y',color='#DDE4E7',lw=.6);ax.set_axisbelow(True)
f.supxlabel('Squared discrepancy relative to pooled uniform measurement',fontsize=10)
f.savefig(fig/'nhanes_allocation.pdf',bbox_inches='tight');plt.close(f)
a=pd.read_csv(p/'noCZ_replicates_expanded.csv').query("method=='quantum corrected'").groupby('split')[['rmse','mae']].mean()
a.to_csv(p/'ablation_summary.csv')
d=pd.read_csv(p/'paired_split_rmse.csv')
f,axs=plt.subplots(1,2,figsize=(8.1,3.7),layout='constrained')
for k,(ax,c) in enumerate(zip(axs,['expanded','fasting'])):
 t=d[d.cohort==c].set_index('split').copy()
 if not k:t['CZ removed']=a.rmse
 keys=['expanded classical','expanded RFF','expanded RBF','rich classical sensitivity','quantum naive']+(['CZ removed'] if not k else [])
 names=['Classical base','Random Fourier','RBF landmarks','Rich classical','Naive hybrid']+(['Hybrid without CZ'] if not k else [])
 ax.axvline(0,color='#707e88',ls='--',lw=1)
 for i,m in enumerate(keys):
  vals=(t['quantum corrected']-t[m]).values*1000
  ax.scatter(vals,i+np.linspace(-.16,.16,5),s=18,alpha=.63,c='#21638b' if i!=5 else '#00816a',lw=0)
  ax.plot(vals.mean(),i,'D',ms=6,color='#112f43',mec='white',mew=.65)
 ax.set(yticks=np.arange(len(keys)),yticklabels=names,ylim=(len(keys)-.45,-.55))
 ax.tick_params(axis='y',length=0);ax.grid(axis='y',color='#DDE4E7',lw=.6);ax.set_axisbelow(True)
 ax.set_title(['Primary cohort','Fasting cohort'][k],fontsize=11,fontweight='bold')
f.supxlabel('1,000 × (corrected hybrid RMSE − comparator RMSE)',fontsize=10)
f.savefig(fig/'expanded_comparison.pdf',bbox_inches='tight')
