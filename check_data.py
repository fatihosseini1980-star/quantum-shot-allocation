"""Check both analytical cohorts against local public NHANES XPT files."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
p=Path(__file__).resolve().parent
if len(sys.argv)!=2:
    raise SystemExit("Usage: python check_data.py /path/to/nhanes-xpt")
src=Path(sys.argv[1])
def load(k):
    path=src/(k+'_L.xpt')
    if not path.exists():
        path=src/(k+'_L.XPT')
    d=pd.read_sas(path,format='xport').set_index('SEQN')
    assert d.index.is_unique
    return d
d=load('DEMO')
for k in 'GHB BMX HDL BPXO HSCRP TCHOL VID GLU INS'.split():
 t=load(k);d=d.join(t[t.columns.difference(d.columns)])
d=d.rename(columns={'RIDAGEYR':'Age','RIAGENDR':'Sex','LBXGH':'HbA1c','BMXBMI':'BMI','LBDHDD':'HDL'})
for k,nm in [('SY','SBP'),('DI','DBP')]:
 d[nm]=d[['BPXO'+k+str(j) for j in [1,2,3]]].mean(axis=1)
d['logCRP']=np.log(d.LBXHSCRP);d['logGlucose']=np.log(d.LBXGLU);d['logInsulin']=np.log1p(d.LBXIN)
# pandas 2.2.3 can read SAS zeros as ~5.4e-79.
for key in ['WTPH2YR','WTSAF2YR']:
 d.loc[d[key].abs()<1e-50,key]=0.
x=d.query('RIDSTATR==2 and Age>=20 and WTPH2YR>0 and RIDEXPRG!=1')
t=x.dropna(subset=['HbA1c','BMI','Sex','Age','HDL','SBP'])
print(len(d),d.RIDSTATR.eq(2).sum(),len(x),len(t));print(t[['BMXWAIST','LBXVIDMS','DBP','logCRP','LBXTC']].isna().sum())
for nm,w in [('expanded','WTPH2YR'),('fasting','WTSAF2YR')]:
 z=pd.read_csv(p/f'expanded/cohort_{nm}.csv').set_index('SEQN')
 a=t.loc[t[w]>0,z.columns].dropna()
 print(nm,len(a),len(z),len(a.index.symmetric_difference(z.index)),a.groupby(['SDMVSTRA','SDMVPSU']).ngroups)
 assert a.index.is_unique and z.index.is_unique and set(a.index)==set(z.index)
 print('max absolute difference',np.abs(a-z).max().max())
 np.testing.assert_allclose(a.loc[z.index].values,z.values,atol=1e-10,rtol=1e-10)
 print('pregnancy',d.loc[a.index,'RIDEXPRG'].value_counts(dropna=False))
