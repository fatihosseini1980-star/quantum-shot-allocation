from pathlib import Path
import pandas as pd,numpy as np,matplotlib.pyplot as plt
P=Path(__file__).parent
files=[P/'replicates_expanded.csv',P/'replicates_fasting.csv'];d=pd.concat([pd.read_csv(p) for p in files if p.exists()],ignore_index=True)
metrics=['rmse','mae','bmi_shot_mse','sex_shot_mse','bmi_signed','sex_signed']
s=d.groupby(['cohort','n','split','method'],as_index=False)[metrics].mean();s=pd.concat([s,pd.read_csv(P/'classical_sensitivity.csv')],ignore_index=True);s.to_csv(P/'split_summary.csv',index=False);o=s.groupby(['cohort','n','method'],as_index=False)[metrics].mean();o.to_csv(P/'overall_summary.csv',index=False)
wide=s.pivot(index=['cohort','n','split'],columns='method',values='rmse').reset_index();wide.to_csv(P/'paired_split_rmse.csv',index=False)
# Equal partition weights, weighted error within each partition.
for name,t in wide.groupby('cohort'):
 fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained');a=np.arange(len(t));
 for m,marker in [('expanded classical','o'),('expanded RFF','s'),('expanded RBF','^'),('quantum naive','v'),('quantum corrected','D'),('rich classical sensitivity','P')]:
  ax.plot(a+1,t[m],marker=marker,label=m)
 ax.set(xticks=a+1,xlabel='PSU partition',ylabel='Weighted held-out RMSE (HbA1c %)',title=f'NHANES: {name} cohort (n={t.n.iloc[0]})');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8,ncol=2);fig.savefig(P/f'{name}_rmse.png',dpi=300);plt.close(fig)
print(o.to_string(index=False));print(wide.to_string(index=False));
