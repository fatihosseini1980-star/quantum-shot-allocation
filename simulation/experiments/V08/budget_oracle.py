import extended as s
import numpy as np,pandas as pd
from pathlib import Path
rng=np.random.default_rng(2026121484);z,p,o,f,h,m,g,alt,e,eps=s.setup(rng,80000);q=f.shape[1]; second=(p@(o[:,:,None]*o[:,None,:]).reshape(len(o),-1)).reshape(-1,q,q);Sigma=second-f[:,:,None]*f[:,None,:];rows=[]
for rho in [.7,.95]:
 X,y=s.xy(m,g,e,eps,rho);W=np.column_stack([np.ones(len(z)),X,h,f]);H=W.T@W/len(z);theta=np.linalg.solve(H,W.T@y/len(z));B=np.linalg.solve(H,np.eye(W.shape[1])[:,1:4]);r=y-W@theta;t=W@B;bf=B[-q:,:];gam=theta[-q:];v=r[:,None,None]*bf[None,:,:]-gam[None,:,None]*t[:,None,:];a=np.einsum('nqi,nqr,nri->ni',v,Sigma,v);sg=np.einsum('i,nij,j->n',gam,Sigma,gam);sb=np.einsum('qi,nqr,ri->ni',bf,Sigma,bf);cross=np.einsum('qi,nqr,r->ni',bf,Sigma,gam);c=sb*sg[:,None]+cross**2;A=np.var(t*r[:,None],axis=0,ddof=1).mean();D=a.mean();E=c.mean();opt=max(2,1+np.sqrt(E/A));rows.append((rho,A,D,E,opt))
pd.DataFrame(rows,columns=['rho','A','D','E','continuous_optimum']).to_csv(Path(__file__).parent/'budget_oracle.csv',index=False)
