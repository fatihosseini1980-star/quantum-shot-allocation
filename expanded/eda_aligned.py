"""Rebuild all descriptive displays on the exact expanded 5121-person analysis cohort."""
from pathlib import Path
import pandas as pd,numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).parent; F=P.parent/'figures';F.mkdir(exist_ok=True)
d=pd.read_csv(P/'cohort_expanded.csv');raw=pd.read_csv(P/'analysis_complete_cases.csv'); fast=pd.read_csv(P/'cohort_fasting.csv');w=d.WTPH2YR.to_numpy(); n=len(d);assert n==5121 and len(fast)==2631 and set(fast.SEQN)<=set(d.SEQN) and d.SEQN.is_unique
# Source input is the original 5249-person cohort augmented with the released modules.
assert len(raw)==5249 and set(d.SEQN)<=set(raw.SEQN)
lab={'Age':'Age (years)','BMI':'BMI (kg/m²)','HbA1c':'HbA1c (%)','HDL':'HDL-C (mg/dL)','SBP':'SBP (mmHg)','DBP':'DBP (mmHg)','logCRP':'log hs-CRP','BMXWAIST':'Waist (cm)','LBXTC':'Total cholesterol (mg/dL)','LBXVIDMS':'Vitamin D (nmol/L)'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.dpi':300})
blue='#28678c'; teal='#138a87'; orange='#cf7333'
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),bbox_inches='tight',dpi=300);plt.close(fig)
def wm(x,ww=w):return np.average(x,weights=ww)
def wq(x,q):
 o=np.argsort(x);xx=np.asarray(x)[o];ww=w[o];return np.interp(q,(np.cumsum(ww)-.5*ww)/ww.sum(),xx)
rows=[]
for k,title in lab.items():
 x=d[k].to_numpy();q=np.quantile(x,[.25,.5,.75]);m=wm(x);rows.append(dict(variable=k,label=title,n=n,mean=x.mean(),sd=x.std(ddof=1),q1=q[0],median=q[1],q3=q[2],weighted_mean=m,weighted_sd=np.sqrt(wm((x-m)**2)),weighted_median=wq(x,.5)))
pd.DataFrame(rows).to_csv(P/'eda_descriptive_5121.csv',index=False)
flow=[('Interviewed participants',11933),('Examined participants',8860),('Eligible adults',5755),('Initial complete cases',5249),('Expanded clinical cohort',5121),('Fasting sensitivity cohort',2631)]
pd.DataFrame(flow,columns=['stage','n']).to_csv(P/'eda_flow_5121.csv',index=False)

def hist(ax,k):
 x=d[k].to_numpy();bins=np.histogram_bin_edges(x,bins=28);ax.hist(x,bins=bins,weights=w/w.sum()*100,color=blue,alpha=.72,label='Weighted');ax.hist(x,bins=bins,weights=np.ones(n)*100/n,histtype='step',color='#30343a',lw=1.25,label='Unweighted');ax.axvline(wq(x,.5),color=orange,ls='--',lw=1);ax.set_xlabel(lab[k]);ax.set_ylabel('Percent per bin');ax.grid(axis='y',alpha=.15)
fig,axs=plt.subplots(2,3,figsize=(10,5.3),constrained_layout=True)
for ax,k in zip(axs.flat,['Age','BMI','HbA1c','HDL','SBP']):hist(ax,k)
ax=axs.flat[-1];ps=d.Sex.eq(2).to_numpy();xx=np.arange(2);ax.bar(xx-.16,[100*(~ps).mean(),100*ps.mean()],.31,color='#8d99a6',label='Unweighted');ax.bar(xx+.16,[100*wm(~ps),100*wm(ps)],.31,color=blue,label='Weighted');ax.set_xticks(xx,['Male','Female']);ax.set_ylabel('Percent');ax.legend(frameon=False,fontsize=8);axs.flat[0].legend(frameon=False,fontsize=8);save(fig,'fig02_distributions')
fig,axs=plt.subplots(2,3,figsize=(10,5.2),constrained_layout=True)
for ax,k in zip(axs.flat,['DBP','logCRP','BMXWAIST','LBXTC','LBXVIDMS']):hist(ax,k)
axs.flat[-1].axis('off');axs.flat[0].legend(frameon=False,fontsize=8);save(fig,'expanded_distributions')
# marginal profiles, no uncertainty claims
rr=[]
fig,axs=plt.subplots(2,4,figsize=(11,5.2),constrained_layout=True)
for j,k in enumerate(['Age','HDL','SBP','BMXWAIST']):
 x=d[k].to_numpy();bins=pd.qcut(x,10,duplicates='drop');
 for i,o in enumerate(['HbA1c','BMI']):
  yy=d[o].to_numpy();a=axs[i,j];center=[];means=[]
  for g in bins.categories:
   m=bins==g;center.append(wm(x[m],w[m]));means.append(wm(yy[m],w[m]));rr.append(dict(input=k,outcome=o,center=center[-1],mean=means[-1],n=int(m.sum())))
  a.plot(center,means,'o-',color=teal if i==0 else blue,ms=3.8,lw=1.7);beta=np.linalg.lstsq(np.c_[np.ones(n),x]*np.sqrt(w)[:,None],yy*np.sqrt(w),rcond=None)[0];a.plot(center,beta[0]+beta[1]*np.array(center),'--',color='0.5',lw=1);a.set_xlabel(lab[k]);a.set_ylabel(lab[o]);a.grid(alpha=.15)
pd.DataFrame(rr).to_csv(P/'eda_profiles_5121.csv',index=False);save(fig,'fig04_nuisance_curves')
# 5 by 5 age x HDL, weighted cell means
ag=pd.qcut(d.Age,5,duplicates='drop');hg=pd.qcut(d.HDL,5,duplicates='drop');rec=[];fig,axs=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
for o,ax in zip(['HbA1c','BMI'],axs):
 vals=np.full((len(ag.cat.categories),len(hg.cat.categories)),np.nan)
 for i,g in enumerate(ag.cat.categories):
  for j,h in enumerate(hg.cat.categories):
   m=((ag==g)&(hg==h)).to_numpy();v=wm(d[o].to_numpy()[m],w[m]) if m.sum()>=30 else np.nan;vals[i,j]=v;rec.append(dict(outcome=o,age_bin=str(g),hdl_bin=str(h),n=int(m.sum()),mean=v))
 im=ax.imshow(vals,aspect='auto',origin='lower',cmap='viridis');fig.colorbar(im,ax=ax,shrink=.8,label=lab[o]);ax.set_xticks(range(len(hg.cat.categories)),[f'{g.left:.0f}–{g.right:.0f}' for g in hg.cat.categories],rotation=35,ha='right');ax.set_yticks(range(len(ag.cat.categories)),[f'{g.left:.0f}–{g.right:.0f}' for g in ag.cat.categories]);ax.set_xlabel('HDL-C (mg/dL)');ax.set_ylabel('Age (years)');ax.set_title(lab[o]);
 for (i,j),v in np.ndenumerate(vals):
  if np.isfinite(v):ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if v<np.nanmean(vals) else 'black')
pd.DataFrame(rec).to_csv(P/'eda_joint_5121.csv',index=False);save(fig,'fig05_age_hdl')
# weighted correlation from aligned cohort
V=d[list(lab)].to_numpy();VV=V-np.average(V,axis=0,weights=w);C=VV.T@(VV*w[:,None])/w.sum();rho=C/np.sqrt(np.outer(np.diag(C),np.diag(C)));pd.DataFrame(rho,index=lab,columns=lab).to_csv(P/'eda_correlation_5121.csv')
