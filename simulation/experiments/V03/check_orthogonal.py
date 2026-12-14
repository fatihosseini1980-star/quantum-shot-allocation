import numpy as np,pandas as pd
from pathlib import Path
from pilot import circuit
rng=np.random.default_rng(2026121804);p,obs,phi=circuit(np.array([[.4,-1.2,.7]]),4);p=p[0];phi=phi[0];Sigma=(obs-phi).T@(p[:,None]*(obs-phi));a=rng.normal(size=len(phi));b=rng.normal(size=len(phi));beta=1.5;u=.8;r=-.5;d=b-beta*a;t=r*a+u*d;A=t@Sigma@t;B=(a@Sigma@a)*(d@Sigma@d)+(a@Sigma@d)**2
rows=[]
for S in [2,8,32,128]:
 c=rng.multinomial(S,p,size=60000);f=c@obs/S;e=f-phi;second=(c@(obs[:,:,None]*obs[:,None,:]).reshape(len(obs),-1)).reshape(-1,len(phi),len(phi))/S;C=(second-f[:,:,None]*f[:,None,:])/(S-1);score=(u-e@a)*(r-e@d)-np.einsum('i,nij,j->n',a,C,d);theory=A/S+B/(S*(S-1));emp=score.var(ddof=1);rows.append([S,theory,emp,(emp-theory)/theory,score.mean(),u*r])
pd.DataFrame(rows,columns=['shots','theory','empirical','relative_error','mean_score','true_score']).to_csv(Path(__file__).parent/'orthogonal_variance.csv',index=False)
