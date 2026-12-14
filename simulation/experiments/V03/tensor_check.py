"""Exploratory follow-up on independent data, adding a generic pairwise Legendre dictionary."""
import numpy as np,pandas as pd
from pathlib import Path
from numpy.polynomial.legendre import legvander
from pilot import circuit
from hybrid import measure,fit
from orthogonal import dml
P=Path(__file__).parent
rng=np.random.default_rng(2026121805); n=1000; R=100
zcal=rng.uniform(-np.pi,np.pi,(20000,3)); _,_,fc=circuit(zcal,4); gam=np.linspace(1,.4,fc.shape[1])*(-1.)**np.arange(fc.shape[1]);gam/=np.std(fc@gam);center=np.mean(fc@gam)
rows=[]
for rep in range(R):
 z=rng.uniform(-np.pi,np.pi,(n,3));p,obs,f=circuit(z,4);h=np.column_stack([np.ones(n),np.sin(z),np.cos(z)]);vpoly=[legvander(z[:,j]/np.pi,5)[:,1:]*np.sqrt(2*np.arange(1,6)+1) for j in range(3)];basis=np.column_stack([np.ones(n),*vpoly,*[(vpoly[j][:,:,None]*vpoly[k][:,None,:]).reshape(n,-1) for j,k in [(0,1),(0,2),(1,2)]]]);fs,C=measure(p,obs,32,rng);folds=rng.permutation(np.arange(n)%3);v=rng.normal(size=n);eps=rng.normal(size=n);fq=f@gam-center;gc=np.sin(z[:,0])+.6*np.cos(z[:,1]);alt=.7*np.sin(z[:,0]*z[:,2]/2)
 for scen,m,g in [('mixed',.7*gc+.6*fq,gc+fq),('shared_omission',.7*gc+.9*alt,gc+alt)]:
  x=m+v;y=1.5*x+g+eps;Y=np.column_stack([x,y]);truth=np.column_stack([m,1.5*m+g]);
  for name,F,cv,fx in [('Tensor classical',basis,None,None),('Tensor hybrid corrected',np.column_stack([basis,fs]),C,np.column_stack([basis,f])),('Compact hybrid corrected',np.column_stack([h,fs]),C,np.column_stack([h,f]))]:
   beta,se,D,rm,rl=dml(F,cv,Y,folds,Fexact=fx,truth=truth)[0];rows.append([rep,scen,name,beta,se,D,rm,rl])
 if (rep+1)%25==0:print(rep+1,flush=True)
d=pd.DataFrame(rows,columns=['rep','scenario','method','beta','se','denominator','rmse_m','rmse_l']);d.to_csv(P/'tensor_replicates.csv',index=False);d['err']=d.beta-1.5;d['sq']=d.err**2;d['coverage']=np.where(d.beta.notna(),np.abs(d.err)<=1.96*d.se,np.nan);d.groupby(['scenario','method']).agg(bias=('err','mean'),mse=('sq','mean'),coverage=('coverage','mean'),rmse_m=('rmse_m','mean'),rmse_l=('rmse_l','mean'),reps=('rep','count')).reset_index().to_csv(P/'tensor_summary.csv',index=False)
