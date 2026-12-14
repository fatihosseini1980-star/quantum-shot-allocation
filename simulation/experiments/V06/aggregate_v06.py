from pathlib import Path
import pandas as pd,numpy as np
from adaptive import summ
P=Path(__file__).parent
for kind,keys,extra,base,alts in [('adaptive',['readout','scenario','method'],['zero_fraction','rmse_m','rmse_l'],'classical',['fixed hybrid','adaptive hybrid']),('allocation',['scenario','budget','method'],['objective','total_shots','min_shots','max_shots'],'uniform',['adaptive','oracle'])]:
 d=pd.concat([pd.read_csv(x) for x in sorted((P/'batches').glob('*/'+kind+'_replicates.csv'))],ignore_index=True)
 assert d.rep.nunique()==500 and not d.duplicated(['rep']+keys).any() and len(d)==9000
 d.to_csv(P/(kind+'_replicates.csv'),index=False);summ(d,keys,extra).to_csv(P/(kind+'_summary.csv'),index=False)
 d['sq']=(d.beta-1.5)**2;out=[];group=keys[:-1]
 for k,g in d.groupby(group):
  p=g.pivot(index='rep',columns='method',values='sq'); pairs=[(alt,base) for alt in alts]
  if kind=='adaptive':pairs.append(('adaptive hybrid','fixed hybrid'))
  for alt,ref in pairs:
   x=(p[alt]-p[ref]).dropna();out.append(dict(zip(group,k))|dict(comparison=alt+' minus '+ref,mean=x.mean(),mcse=x.std(ddof=1)/np.sqrt(len(x)),n=len(x)))
 pd.DataFrame(out).to_csv(P/(kind+'_paired.csv'),index=False)
