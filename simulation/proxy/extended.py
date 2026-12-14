import numpy as np, pandas as pd
from pathlib import Path
from pilot import circuit
from hybrid import measure
from vector_sim import fit, stabilize, BETA
from numpy.polynomial.legendre import legvander
P=Path(__file__).parent
R=100; RHOS=[0.,.7,.95]; SS=[8,16,32,64,128,256,512]; LS=np.array([0,.0001,.0003,.001,.003,.01,.02,.05,.1,.2])
cal=np.random.default_rng(2026121407);z=cal.uniform(-np.pi,np.pi,(16000,3));_,_,fc=circuit(z,4);gam=np.linspace(1,.4,7)*(-1.)**np.arange(7);gam/=np.std(fc@gam);center=(fc@gam).mean()
def setup(rng,n):
 z=rng.uniform(-np.pi,np.pi,(n,3)); p,o,f=circuit(z,4); h=np.column_stack([np.sin(z),np.cos(z)]); fq=f@gam-center; gc=np.sin(z[:,0])+.6*np.cos(z[:,1]); alt=.7*np.sin(z[:,0]*z[:,2]/2); m=np.column_stack([.7*gc+.6*fq,-.4*gc+.5*fq,.3*gc-.4*fq]);return z,p,o,f,h,m,gc+fq,alt,rng.normal(size=(n,3)),rng.normal(size=n)
def xy(m,g,e,eps,rho,alt=None):
 X=m+e@np.linalg.cholesky((1-rho)*np.eye(3)+rho*np.ones((3,3))).T
 if alt is not None:X=X+alt[:,None]*np.array([.8,-.4,.5]);g=g+alt
 return X,X@BETA+g+eps

def ridge_risk(W,y,C):
 n,d=W.shape;G=W.T@W/n;G[10:,10:]-=C.mean(0); H,fl=stabilize(G);v=W.T@y/n;th=np.linalg.solve(H,v);b=th[1:4];score=W*(y-W@th)[:,None];score[:,10:]+=np.einsum('nij,j->ni',C,th[10:]); infl=score@np.linalg.solve(H,np.eye(d)[:,1:4]);V=np.cov(infl,rowvar=False)/n
 K=np.linalg.inv(np.linalg.inv(H)[1:4,1:4]);ev,U=np.linalg.eigh(K); b0=U.T@b;v0=np.diag(U.T@V@U); shrink=ev[None,:]/(ev[None,:]+LS[:,None]);risk=((shrink-1)**2*(b0*b0-v0)+shrink**2*v0).sum(1);j=np.argmin(risk);res=U@(shrink[j]*b0)
 return res,LS[j],fl

def rich(z):
 v=legvander(z/np.pi,5)[...,1:]; return np.column_stack([v.reshape(len(z),-1)]+[(v[:,j,:3,None]*v[:,k,None,:3]).reshape(len(z),-1) for j in range(3) for k in range(j+1,3)])
def orth(X,y,h,F,C,perm,lam=.002):
 n=len(y); d=h.shape[1];q=F.shape[1];w=np.column_stack([np.ones(n),h,F]);T=np.column_stack([X,y]);U=np.empty_like(X);V=np.empty(n);adj=np.zeros((n,3,3));adjv=np.zeros((n,3));floors=[]
 for te in np.array_split(perm,3):
  tr=np.setdiff1d(np.arange(n),te);A=w[tr];G=A.T@A/len(tr);k=1+d
  if q:G[k:,k:]-=C[tr].mean(0)
  sch=G[1:,1:]-np.outer(G[1:,0],G[0,1:])/G[0,0];ev,Q=np.linalg.eigh(sch);delta=np.maximum(.002-ev,0);G[1:,1:]+=(Q*delta)@Q.T+lam*np.eye(len(ev));t=np.linalg.solve(G,A.T@T[tr]/len(tr));r=T[te]-w[te]@t;U[te]=r[:,:3];V[te]=r[:,3];floors.append(delta.max())
  if q:
   a=t[k:,:3];b=t[k:,3];adj[te]=np.einsum('qa,nqr,rb->nab',a,C[te],a);adjv[te]=np.einsum('qa,nqr,r->na',a,C[te],b)
 A=U[:,:,None]*U[:,None,:]-adj;v=U*V[:,None]-adjv;G=A.mean(0);ev,Q=np.linalg.eigh(G);fl=np.maximum(.002-ev,0);H=G+(Q*fl)@Q.T;b=np.linalg.solve(H,v.mean(0));score=v-np.einsum('nij,j->ni',A,b);se=(score@np.linalg.inv(H)).std(0,ddof=1)/np.sqrt(n);return b,se,max(max(floors),fl.max())
def record(rows,rep,rho,S,n,scenario,method,b,se=None,lam=np.nan,fl=np.nan):
 err=b-BETA;rows.append((rep,rho,S,n,scenario,method,*b,np.mean(err**2),np.mean(abs(err)<=1.96*se) if se is not None else np.nan,np.mean(2*1.96*se) if se is not None else np.nan,lam,fl))
def summarize(rows,name):
 df=pd.DataFrame(rows,columns=['rep','rho','shots','n','scenario','method','b1','b2','b3','mse','coverage','width','lambda','floor']);df.to_csv(P/f'{name}_replicates.csv',index=False);df['active']=df.floor>1e-10;df['positive_lambda']=df['lambda'].gt(0).where(df['lambda'].notna());out=df.groupby(['rho','shots','n','scenario','method']).agg(mse=('mse','mean'),mcse=('mse','sem'),coverage=('coverage','mean'),width=('width','mean'),mean_lambda=('lambda','mean'),positive_lambda=('positive_lambda','mean'),floor_rate=('active','mean'),reps=('rep','count')).reset_index();out.to_csv(P/f'{name}_summary.csv',index=False)
 if name=='ridge': ref='corrected'
 elif name=='orthogonal':ref='compact corrected'
 else:return
 key=['rep','rho','shots','n','scenario'];p=df.pivot(index=key,columns='method',values='mse');delta=p.subtract(p[ref],axis=0).drop(columns=ref);delta.groupby(level=list(range(1,len(key)))).agg(['mean','sem']).to_csv(P/f'{name}_paired.csv')

def run_ridge():
 rng=np.random.default_rng(2026121481);rows=[]
 for r in range(R):
  z,p,o,f,h,m,g,alt,e,eps=setup(rng,600);draws={S:measure(p,o,S,rng) for S in SS}
  for rho in RHOS:
   X,y=xy(m,g,e,eps,rho);base=np.column_stack([np.ones(len(y)),X,h]);
   for S,(F,C) in draws.items():
    W=np.column_stack([base,F]);b,se,fl,_=fit(W,y,C);record(rows,r,rho,S,600,'matched','corrected',b,se,fl=fl);b,se,fl,_=fit(W,y,C,ridge=.02);record(rows,r,rho,S,600,'matched','fixed ridge',b,se,lam=.02,fl=fl);b,l,fl=ridge_risk(W,y,C);record(rows,r,rho,S,600,'matched','adaptive ridge',b,lam=l,fl=fl)
 summarize(rows,'ridge')
def run_orthogonal():
 rng=np.random.default_rng(2026121482);rows=[]
 for r in range(R):
  z,p,o,f,h,m,g,alt,e,eps=setup(rng,600);F,C=measure(p,o,32,rng);perm=rng.permutation(600);hr=np.column_stack([h,rich(z)]);empty=np.empty((600,0))
  for rho in [0.,.95]:
   for scen in ['matched','shared omission']:
    X,y=xy(m,g,e,eps,rho,alt if scen!='matched' else None);W=np.column_stack([np.ones(600),X,h,F]);b,se,fl,_=fit(W,y,C);record(rows,r,rho,32,600,scen,'compact corrected',b,se,fl=fl)
    for name,H,Q,D in [('DML compact',h,F,C),('DML rich classical',hr,empty,None),('DML rich hybrid',hr,F,C)]:
     b,se,fl=orth(X,y,H,Q,D,perm);record(rows,r,rho,32,600,scen,name,b,se,fl=fl)
 summarize(rows,'orthogonal')
def run_budget():
 rng=np.random.default_rng(2026121483);rows=[]
 for r in range(R):
  z,p,o,f,h,m,g,alt,e,eps=setup(rng,2400)
  for S in SS[:-1]:
   n=19200//S;F,C=measure(p[:n],o,S,rng)
   for rho in [.7,.95]:
    X,y=xy(m[:n],g[:n],e[:n],eps[:n],rho);base=np.column_stack([np.ones(n),X,h[:n]])
    for name,W,D in [('corrected',np.column_stack([base,F]),C),('naive',np.column_stack([base,F]),None),('exact',np.column_stack([base,f[:n]]),None)]:
     b,se,fl,_=fit(W,y,D,floor=1e-8 if name=='exact' else .002);record(rows,r,rho,S,n,'matched',name,b,se,fl=fl)
 summarize(rows,'budget')
if __name__=='__main__':
 import sys
 globals()['run_'+sys.argv[1]]()
