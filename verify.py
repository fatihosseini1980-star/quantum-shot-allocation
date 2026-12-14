from pathlib import Path
import pandas as pd, numpy as np
root=Path(__file__).parent
e=root/'expanded'
t=pd.concat([pd.read_csv(e/f'review_coefs_{k}.csv') for k in range(5)])
z=pd.concat([pd.read_csv(e/f'review_design_{k}.csv') for k in range(5)])
assert len(t)==12000 and not t.duplicated(['split','fold','batch','method']).any()
assert len(z)==1500 and (z.shots==1024*z.n_train).all() and (z.min_shots>=512).all()
assert np.allclose(t.bmi-t.bmi_ref,t.bmi_delta) and np.allclose(t.sex-t.sex_ref,t.sex_delta)
s=pd.read_csv(e/'review_results.csv').set_index('method')
for key,v in s.iterrows():
    a=t[t.method==key]
    assert len(a)==1500
    assert np.allclose([v.BMI,v.Sex],[(a.bmi_delta**2).mean()*1e9,(a.sex_delta**2).mean()*1e6])
    errs=a.groupby(['split','batch'])[['sse','sae','weight']].sum()
    assert np.allclose([v.RMSE,v.MAE],[np.sqrt(errs.sse/errs.weight).mean(),(errs.sae/errs.weight).mean()])
a=pd.read_csv(e/'ablation_summary.csv')
assert abs(a.rmse.mean()-1.00043)<5e-6 and abs(a.mae.mean()-.53507)<5e-6
d=pd.read_csv(root/'simulation/proxy/replicates.csv')
assert d.groupby(['scenario','weights','method']).rep.nunique().eq(500).all() and len(d)==12000
assert d.floor.max()==0
assert all(abs(pd.read_csv(e/f'cohort_{k}.csv').shape[0]-n)==0 for k,n in [('expanded',5121),('fasting',2631)])
assert len(s)==8 and set(s.index)==set(t.method)
assert z[['split','fold','batch']].drop_duplicates().shape[0]==1500
assert d.groupby(['scenario','weights','method']).size().eq(500).all()
assert set(pd.read_csv(e/'cohort_fasting.csv').SEQN)<=set(pd.read_csv(e/'cohort_expanded.csv').SEQN)
for n,count in [(1,200),(3,200),(4,500),(5,500),(6,500),(7,500)]:
    frame=pd.read_csv(root/'audit'/f'table{n}.csv')
    assert len(frame) and frame.reps.eq(count).all(), n
print('Passed cohort, allocation, budget, prediction, ablation and simulation checks.')
