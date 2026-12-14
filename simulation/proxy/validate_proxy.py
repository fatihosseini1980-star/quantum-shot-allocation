"""Fresh Monte Carlo samples for the classical allocation proxy. Code uses the archived vector generator."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[v]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from extended import setup,xy,BETA
from hybrid import measure
from vector_sim import stabilize
P=Path(__file__).parent
n=600
def allocation(score,avg):
    u=np.sqrt(np.maximum(score,1e-20))
    lo,hi=0,avg/u.mean()*2
    for _ in range(50):
        mid=(lo+hi)/2
        if np.maximum(avg//2 if avg==128 else 32,mid*u).sum()>avg*n:hi=mid
        else:lo=mid
    z=np.maximum(64 if avg==128 else 32,lo*u)
    s=np.floor(z).astype(int)
    s[np.argsort(-(z-s))[:avg*n-s.sum()]]+=1
    assert s.sum()==avg*n and s.min()>=(64 if avg==128 else 32)
    return s
def trial(rng,b,y,w,p,o,f):
    w=w/w.sum()
    def moments(F,C=None):
        W=np.c_[b,F]
        H=W.T@(W*w[:,None])
        if C is not None:H[10:,10:]-=np.einsum('n,nij->ij',w,C)
        return H,W.T@(w*y)
    def fit(m):
        H,h=m; G,delta=stabilize(H)
        return np.linalg.solve(G,h),np.linalg.inv(G)[:,1:4],delta
    def draw(s):return moments(*measure(p,o,s,rng))
    def pool(m):return tuple(.25*a+.75*c for a,c in zip(pilot,m))
    oracle=fit(moments(f))[0][1:4]
    G=b.T@(b*w[:,None])
    rc=y-b@np.linalg.solve(G,b.T@(w*y))
    tc=b@np.linalg.inv(G)[:,1:4]
    proxy=.5*(rc**2/np.mean(rc**2)+(tc**2/np.mean(tc**2,axis=0)).mean(1))
    fp,cp=measure(p,o,32,rng);pilot=moments(fp,cp)
    th,k,_=fit(pilot);W=np.c_[b,fp]
    v=(y-W@th)[:,None,None]*k[None,10:,:]-th[None,10:,None]*(W@k)[:,None,:]
    ac=np.maximum(0,np.einsum('nij,nik,nkj->nj',v,cp*32,v))*w[:,None]**2
    pilot_score=(ac/np.maximum(ac.sum(0),1e-20)).sum(1)
    runs={'uniform':draw(128),'pooled uniform':pool(draw(96)),
          'quantum pilot':pool(draw(allocation(pilot_score,96))),
          'classical pooled':pool(draw(allocation(w*w*proxy,96))),
          'classical single':draw(allocation(w*w*proxy,128))}
    if np.ptp(w)>0:
        runs['weights only']=draw(allocation(w*w,128))
    else:
        runs['weights only']=runs['uniform']
    for key,m in runs.items():
        a,_,floor=fit(m);beta=a[1:4]
        yield key,np.mean((beta-oracle)**2),np.mean((beta-BETA)**2),float(floor>1e-10)
if __name__=='__main__':
    rows=[]
    for rep in range(500):
        gen=np.random.default_rng([971043,rep])
        z,p,o,f,h,m,g,alt,e,eps=setup(gen,n)
        weights=np.exp(.8*gen.normal(size=n))
        for i,sc in enumerate(['matched','shared omission']):
            X,y=xy(m,g,e,eps,.7,alt if i else None);b=np.c_[np.ones(n),X,h]
            for j,(wn,w) in enumerate([('equal',np.ones(n)),('unequal',weights)]):
                for record in trial(np.random.default_rng([971044,rep,i,j]),b,y,w,p,o,f):
                    rows.append((rep,sc,wn,*record))
    d=pd.DataFrame(rows,columns=['rep','scenario','weights','method','shot','total','floor'])
    d.to_csv(P/'replicates.csv',index=False)
    g=d.groupby(['scenario','weights','method'])
    s=g[['shot','total','floor']].mean()
    for v in ['shot','total']:
        u=d.pivot(index=['scenario','weights','rep'],columns='method',values=v)
        for ref in ['uniform','quantum pilot']:
            x=u.sub(u[ref],axis=0).stack().groupby(level=[0,1,3])
            s[v+'_diff_vs_'+ref]=x.mean()
            s[v+'_mcse_vs_'+ref]=x.sem()
    s.to_csv(P/'summary.csv');print(s.to_string())
