"""Run after allocation_review.py 0 through 4. Conditional MC uncertainty over batches, holding each fold fixed."""
from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).parent
d=pd.concat([pd.read_csv(P/f'review_coefs_{s}.csv') for s in range(5)])
assert len(d)==12000 and d.groupby(['split','fold','batch']).method.nunique().eq(8).all()
d['BMI']=d.bmi_delta**2*1e9
d['Sex']=d.sex_delta**2*1e6
s=d.groupby(['split','batch','method'])[['sse','sae','weight']].sum()
s['RMSE']=np.sqrt(s.sse/s.weight);s['MAE']=s.sae/s.weight
o=s.groupby('method')[['RMSE','MAE']].mean().join(d.groupby('method')[['BMI','Sex']].mean())
print(o.to_string(float_format='%.8f'))
o.to_csv(P/'review_results.csv')
r=[]
for v in ['BMI','Sex']:
 t=d.pivot(index=['split','fold','batch'],columns='method',values=v)
 for k in t:
  if k=='Corrected adaptive':continue
  x=t['Corrected adaptive']-t[k];g=x.groupby(level=[0,1])
  se=np.sqrt((g.var()/g.count()).sum())/len(g)
  r.append([v,k,x.mean(),se,(x.groupby(level=0).mean()<0).sum(),(g.mean()<0).sum(),100*(1-t['Corrected adaptive'].mean()/t[k].mean())])
r=pd.DataFrame(r,columns=['metric','comparator','adaptive_minus_comparator','conditional_MCSE','splits_lower','folds_lower','pct_reduction'])
print(r.to_string(index=False));r.to_csv(P/'review_mcse.csv',index=False)
d['subset']=np.where(d.batch<12,'initial12','additional48')
d.groupby(['subset','method'])[['BMI','Sex']].mean().to_csv(P/'stage_sensitivity.csv')
d.groupby('method')[['bmi_delta','sex_delta','bmi','sex','bmi_ref','sex_ref']].mean().to_csv(P/'signed_discrepancies.csv')
rows=[]
for v in ['BMI','Sex']:
    t=d.pivot(index=['split','fold','batch'],columns='method',values=v)
    for k in t:
        ref='Single stage classical proxy'
        if k==ref:continue
        x=t[k]-t[ref];g=x.groupby(level=[0,1])
        se=np.sqrt((g.var()/g.count()).sum())/len(g)
        rows.append([v,k,x.mean(),se,(x.groupby(level=0).mean()>0).sum(),(g.mean()>0).sum(),100*(1-t[ref].mean()/t[k].mean())])
pd.DataFrame(rows,columns=['metric','comparator','comparator_minus_single_proxy','conditional_MCSE','proxy_lower_partitions','proxy_lower_fits','proxy_pct_reduction']).to_csv(P/'single_stage_contrasts.csv',index=False)
