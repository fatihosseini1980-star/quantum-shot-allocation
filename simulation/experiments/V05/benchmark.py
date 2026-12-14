import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,pandas as pd
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.preprocessing import SplineTransformer
from pathlib import Path
from pilot import circuit
from hybrid import measure
P=Path(__file__).parent
LAM=[.001,.01,.1]; WS=[0,.25,1,4,16]
def kernels(z):
 d=cdist(z,z,'sqeuclidean'); K=[np.exp(-d/(2*b*b)) for b in [.35,.8,1.8]]
 spl=SplineTransformer(knots=np.tile(np.linspace(-np.pi,np.pi,6)[:,None],(1,3)),degree=3,include_bias=True).fit_transform(z)
 G=[b@b.T for b in np.split(spl,3,axis=1)];K.append((sum(G)+sum(G[i]*G[j] for i in range(3) for j in range(i)))/6);return K

def candidates(K,F,C,Y,tr,te,grid=None):
 n=len(tr); A=K[np.ix_(tr,tr)];B=K[np.ix_(te,tr)];cm=A.mean(0);gm=cm.mean();Ac=A-cm[None,:]-cm[:,None]+gm; Bc=B-B.mean(1)[:,None]-cm[None,:]+gm
 v,U=eigh(Ac,check_finite=False);v=np.maximum(v,0);Fc=F[tr]-F[tr].mean(0);Yc=Y[tr]-Y[tr].mean(0);Uf=U.T@Fc;Uy=U.T@Yc;BU=Bc@U;q=F.shape[1];out={}
 for lam in LAM:
  weights=range(len(WS)) if grid is None else grid.get(lam,[])
  if not weights:continue
  rr=n*lam/(v+n*lam);diag=(U*U)@rr-1/n
  G=(Uf.T*rr)@Uf/n-np.einsum('n,nij->ij',diag,C[tr])/n
  e,V=eigh(G,check_finite=False);e=np.maximum(e,0);rhs=V.T@((Uf.T*rr)@Uy/n)
  for wi in weights:
   w=WS[wi];ga=np.zeros((q,Y.shape[1])) if w==0 else V@(rhs/(e[:,None]+lam/w))
   pr=Y[tr].mean(0)+(F[te]-F[tr].mean(0))@ga+BU@((Uy-Uf@ga)/(v[:,None]+n*lam));out[lam,wi]=(pr,ga)
 return out

def fit(Ks,F,C,Y,tr,te):
 a,b=np.split(tr,[int(.75*len(tr))]);risk=[];keys=[]
 for ki,K in enumerate(Ks):
  for (lam,wi),(pr,ga) in candidates(K,F,C,Y,a,b).items():
   r=((Y[b]-pr)**2).mean(0)-np.einsum('ik,ij,jk->k',ga,C[b].mean(0),ga);risk.append(r);keys.append((ki,lam,wi))
 risk=np.array(risk); methods={'exact KRR':lambda k:k[0]<3 and k[2]==0,'tensor spline':lambda k:k[0]==3 and k[2]==0,'fixed hybrid':lambda k:k[0]<3 and k[2]==2,'adaptive hybrid':lambda k:k[0]<3};sels={};needed={}
 for name,pred in methods.items():
  ids=np.array([i for i,k in enumerate(keys) if pred(k)]);sel=ids[np.argmin(risk[ids],axis=0)];sels[name]=[keys[i] for i in sel]
  for ki,lam,wi in sels[name]:needed.setdefault(ki,{}).setdefault(lam,set()).add(wi)
 cache={}
 for ki,grid in needed.items():
  for (lam,wi),val in candidates(Ks[ki],F,C,Y,tr,te,grid).items():cache[ki,lam,wi]=val
 return {name:(np.column_stack([cache[k][0][:,j] for j,k in enumerate(sel)]),np.column_stack([cache[k][1][:,j] for j,k in enumerate(sel)]),np.array([WS[k[2]] for k in sel])) for name,sel in sels.items()}

def run(R,n,q,assoc,seed):
 rng=np.random.default_rng(seed);zc=np.random.default_rng(98).uniform(-np.pi,np.pi,(10000,3));_,_,fc=circuit(zc,4);g=np.linspace(1,.4,7)*(-1.)**np.arange(7);g/=np.std(fc@g);center=(fc@g).mean();rows=[]
 for rep in range(R):
  z=rng.uniform(-np.pi,np.pi,(n,3));p,obs,f=circuit(z,q);_,_,f4=circuit(z,4);fq=f4@g-center;gc=np.sin(z[:,0])+.6*np.cos(z[:,1]);alt=.7*np.sin(z[:,0]*z[:,2]/2);ind=np.sin(3*z[:,0]+2*z[:,1])*np.cos(2*z[:,2]);eta=rng.normal(size=n);eps=rng.normal(size=n)
  sc=[('circuit matched',assoc*(.7*gc+.6*fq),gc+fq),('smooth',assoc*(.7*gc+.9*alt),gc+alt),('independent oscillatory',assoc*(.7*gc+ind),gc+ind)]
  Y=np.column_stack([v for _,m,gg in sc for v in (m+eta,1.5*(m+eta)+gg+eps)]);truth=np.column_stack([v for _,m,gg in sc for v in (m,1.5*m+gg)]);F,C=measure(p,obs,32,rng);Ks=kernels(z);fold=rng.permutation(np.arange(n)%3);store={}
  for k in range(3):
   tr=rng.permutation(np.flatnonzero(fold!=k));te=np.flatnonzero(fold==k)
   for name,(pr,ga,w) in fit(Ks,F,C,Y,tr,te).items():
    if name not in store:store[name]=[np.zeros_like(Y),np.zeros((n,len(sc))),np.zeros((n,len(sc))),np.zeros_like(Y)]
    pred,cn,cd,weights=store[name];pred[te]=pr;weights[te]=w
    for j in range(len(sc)):
     a,b=ga[:,2*j:2*j+2].T;cn[te,j]=np.einsum('i,nij,j->n',a,C[te],b);cd[te,j]=np.einsum('i,nij,j->n',a,C[te],a)
  for name,(pred,cn,cd,w) in store.items():
   for j,(scen,_,_) in enumerate(sc):
    u,v=(Y[:,2*j:2*j+2]-pred[:,2*j:2*j+2]).T;num=u*v-cn[:,j];den=u*u-cd[:,j];D=den.mean();beta=num.mean()/D if D>1e-8 else np.nan;se=np.std(num-beta*den,ddof=1)/np.sqrt(n)/D if D>1e-8 else np.nan
    rows.append((rep,n,q,assoc,scen,name,beta,se,np.mean(w[:,2*j:2*j+2]>0),np.sqrt(np.mean((pred[:,2*j]-truth[:,2*j])**2)),np.sqrt(np.mean((pred[:,2*j+1]-truth[:,2*j+1])**2))))
  if (rep+1)%25==0:print(n,q,assoc,rep+1,flush=True)
  if (rep+1)%25==0 or rep+1==R:
   pd.DataFrame(rows,columns=['rep','n','q','association','scenario','method','beta','se','quantum_fraction','rmse_m_noisy','rmse_l_noisy']).to_csv(P/f'replicates_{n}_{q}_{assoc}.csv',index=False)
if __name__=='__main__':
 import sys;run(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]))
