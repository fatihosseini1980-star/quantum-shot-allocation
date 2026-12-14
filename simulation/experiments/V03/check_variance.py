import numpy as np,pandas as pd
from hybrid import measure,coeff,P
from pilot import circuit
rng=np.random.default_rng(20261217); z=np.array([[.4,-1.1,.7]]);p,obs,f=circuit(z,4); h=np.column_stack([np.sin(z),np.cos(z)]);x=np.array([.8]);y=np.array([2.]);m=f.shape[1];theta=rng.normal(size=2+h.shape[1]+m);b=rng.normal(size=len(theta));w=np.column_stack([np.ones(1),x,h,f]);Sigma=(obs.T*p[0])@obs-np.outer(f[0],f[0]);a,c=coeff(x,y,h,f,Sigma[None],theta,b);rows=[];N=60000
for s in [2,8,32,128]:
    F,C=measure(np.repeat(p,N,axis=0),obs,s,rng);W=np.column_stack([np.ones(N),np.repeat(x,N),np.repeat(h,N,axis=0),F]);u=(W@b)*(y[0]-W@theta)+np.einsum('i,nij,j->n',b[-m:],C,theta[-m:]);v=float(a[0]/s+c[0]/(s*(s-1)));rows.append((s,v,u.var(ddof=1),u.mean(),((w@b)*(y-w@theta)).item()))
pd.DataFrame(rows,columns=['shots','theory_var','mc_var','mc_mean','theory_mean']).to_csv(P/'variance_check.csv',index=False)
