"""Reaggregate results for simulation tables from replicate data. Run from unpacked root."""
import pandas as pd,numpy as np
from pathlib import Path
p=Path(__file__).parent/'simulation/experiments'
o=Path(__file__).parent/'audit'
o.mkdir(exist_ok=True)
def get(k,f):return pd.read_csv(p/('V%02d'%k)/(f+'.csv'))
def tab(n,d,keys):
 d=d.copy()
 if 'beta' in d.columns:
  d['bias']=d.beta-1.5
  d['mse']=d.bias**2
  d['coverage']=np.where(d.se.isna(),np.nan,abs(d.bias)<=1.96*d.se)
 cols=[x for x in ['bias','mse','coverage','objective','rmse_noisy','zero_fraction','quantum_fraction','floor_active'] if x in d]
 g=d.groupby(keys);a=g[cols].mean();a['reps']=g.size();a['mcse_mse']=g.mse.sem()
 a.to_csv(o/f'table{n}.csv')
 print(n,len(a),a.reps.unique())
tab(1,get(2,'hybrid_replicates').query('budget==0 or budget==32'),['scenario','method','budget'])
tab(3,pd.concat([get(3,x+'_replicates') for x in ['orthogonal','shared']]).query('n==1000 and shots!=128'),['scenario','method','shots'])
tab(4,get(6,'adaptive_replicates'),['readout','scenario','method'])
tab(5,pd.concat([get(5,'replicates_300_4_0.9'),get(5,'compact_replicates')]),['scenario','method'])
d=get(7,'vector_replicates').query("scenario=='matched'").copy()
e=d[['b1','b2','b3']].values-np.array([1.5,-1,.5]);d['mse']=(e**2).mean(1);d['coverage']=(abs(e)<=1.96*d[['se1','se2','se3']].values).mean(1);d['floor_active']=d.floor>1e-10
tab(6,d,['rho','shots','method'])
tab(7,get(6,'allocation_replicates'),['scenario','budget','method'])
