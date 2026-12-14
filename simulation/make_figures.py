from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
figdir=out.parent/'figures'
figdir.mkdir(exist_ok=True)
v=pd.read_csv(out/'summaries/vector_summary.csv'); v=v[v.scenario=='matched']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(8,2.7),sharey=True)
for ax,rho in zip(axs,[0,.7,.95]):
    z=v[v.rho==rho]
    for method,lab,style in [('naive','Naive quantum','--o'),('corrected','Proposed quantum','-s')]:
        x=z[z.method==method].sort_values('shots'); ax.plot(x.shots,x.mse,style,lw=1.5,ms=3,label=lab)
    ax.axhline(z[z.method=='exact'].mse.iloc[0],ls=':',color='0.35',label='Exact quantum (ref.)');ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks([8,32,128,512],['8','32','128','512']);ax.set_title(r'$\rho_v='+str(rho)+'$');ax.set_xlabel('Shots');ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Mean coefficient MSE');axs[0].legend(frameon=False,fontsize=7);fig.tight_layout();fig.savefig(figdir/'shot_mse.pdf',bbox_inches='tight');plt.close(fig)
b=pd.read_csv(out/'summaries/budget_summary.csv');fig,axs=plt.subplots(1,2,figsize=(7,2.7),sharey=True)
for ax,rho in zip(axs,[.7,.95]):
    z=b[b.rho==rho]
    for method,lab,style in [('naive','Naive quantum','--o'),('corrected','Proposed quantum','-s'),('exact','Exact quantum (ref.)',':^')]:
        x=z[z.method==method].sort_values('shots');ax.errorbar(x.shots,x.mse,yerr=x.mcse,fmt=style,lw=1.3,ms=3,capsize=2,label=lab)
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks([8,16,32,64,128,256],['8','16','32','64','128','256']);ax.set_title(r'$\rho_v='+str(rho)+'$');ax.set_xlabel('Shots per observation');ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Mean coefficient MSE');axs[0].legend(frameon=False,fontsize=7);fig.tight_layout();fig.savefig(figdir/'budget_mse.pdf',bbox_inches='tight');plt.close(fig)
