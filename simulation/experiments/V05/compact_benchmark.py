import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd
from pilot import circuit
from hybrid import measure,fit
from pathlib import Path
P=Path(__file__).parent

def main(R=500,n=300,q=4,assoc=.9,seed=8513):
 rng=np.random.default_rng(seed);zc=np.random.default_rng(98).uniform(-np.pi,np.pi,(10000,3));_,_,fc=circuit(zc,4);g=np.linspace(1,.4,7)*(-1.)**np.arange(7);g/=np.std(fc@g);center=(fc@g).mean();rows=[]
 for rep in range(R):
  z=rng.uniform(-np.pi,np.pi,(n,3));p,obs,f=circuit(z,q);_,_,f4=circuit(z,4);fq=f4@g-center;gc=np.sin(z[:,0])+.6*np.cos(z[:,1]);alt=.7*np.sin(z[:,0]*z[:,2]/2);ind=np.sin(3*z[:,0]+2*z[:,1])*np.cos(2*z[:,2]);eta=rng.normal(size=n);eps=rng.normal(size=n)
  sc=[('circuit matched',assoc*(.7*gc+.6*fq),gc+fq),('smooth',assoc*(.7*gc+.9*alt),gc+alt),('independent oscillatory',assoc*(.7*gc+ind),gc+ind)]
  F,C=measure(p,obs,32,rng);fold=rng.permutation(np.arange(n)%3)
  for k in range(3):rng.permutation(np.flatnonzero(fold!=k)) # match benchmark stream
  H=np.column_stack([np.sin(z),np.cos(z)])
  for scen,m,gg in sc:
   x=m+eta;y=1.5*x+gg+eps
   for name,C0 in [('compact naive',None),('compact corrected',C)]:
    th,se,_,_=fit(x,y,H,F,C0,floor=.002);rows.append((rep,n,q,assoc,scen,name,th[1],se,1.,np.nan,np.nan))
  if (rep+1)%100==0:print(rep+1,flush=True)
 pd.DataFrame(rows,columns=['rep','n','q','association','scenario','method','beta','se','quantum_fraction','rmse_m_noisy','rmse_l_noisy']).to_csv(P/'compact_replicates.csv',index=False)
if __name__=='__main__':main()
