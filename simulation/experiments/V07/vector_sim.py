import numpy as np,pandas as pd
from pathlib import Path
from pilot import circuit
from hybrid import measure
from scipy.stats import norm
P=Path(__file__).parent
BETA=np.array([1.5,-1.,.5]); SHOTS=[8,16,32,64,128,256,512]; RHOS=[0.,.7,.95]; N=600; R=500; BOOT_R=100; B=199

def stabilize(G,ridge=0,floor=.002):
    G=G.copy();G[...,1:4,1:4]+=ridge*np.eye(3)
    A=G[...,:4,:4]; B=G[...,:4,4:]; sch=G[...,4:,4:]-np.swapaxes(B,-1,-2)@np.linalg.solve(A,B)
    e,U=np.linalg.eigh(sch); d=np.maximum(floor-e,0);G[...,4:,4:]+=(U*d[...,None,:])@np.swapaxes(U,-1,-2)
    return G,d.max(axis=-1)

def fit(W,y,C=None,ridge=0,floor=.002):
    n,d=W.shape;G=W.T@W/n;v=W.T@y/n
    if C is not None:G[10:,10:]-=C.mean(0)
    H,delta=stabilize(G,ridge,floor);theta=np.linalg.solve(H,v);s=W*(y-W@theta)[:,None]
    if C is not None:s[:,10:]+=np.einsum('nij,j->ni',C,theta[10:])
    infl=s@np.linalg.solve(H,np.eye(d)[:,1:4]);se=infl.std(0,ddof=1)/np.sqrt(n)
    return theta[1:4],se,delta,np.linalg.cond(H)

def bootstrap(W,y,C,rng):
    n,d=W.shape; M=W[:,:,None]*W[:,None,:];M[:,10:,10:]-=C
    count=rng.multinomial(n,np.full(n,1/n),size=B)/n
    G=(count@M.reshape(n,-1)).reshape(B,d,d); v=count@(W*y[:,None]);H,f=stabilize(G)
    theta=np.linalg.solve(H,v[...,None])[...,0][:,1:4]
    return np.quantile(theta,[.025,.975],axis=0),np.mean(f>1e-10)

def run():
    rng=np.random.default_rng(2026121407); brng=np.random.default_rng(2026121408)
    zcal=rng.uniform(-np.pi,np.pi,(16000,3));_,_,fc=circuit(zcal,4);gam=np.linspace(1,.4,7)*(-1.)**np.arange(7);gam/=np.std(fc@gam);center=(fc@gam).mean()
    rows=[];boots=[]
    for rep in range(R):
        z=rng.uniform(-np.pi,np.pi,(N,3));p,obs,f=circuit(z,4);h=np.column_stack([np.sin(z),np.cos(z)]);fq=f@gam-center;gc=np.sin(z[:,0])+.6*np.cos(z[:,1]);alt=.7*np.sin(z[:,0]*z[:,2]/2)
        e=rng.normal(size=(N,3));eps=rng.normal(size=N);draws={S:measure(p,obs,S,rng) for S in SHOTS}
        m=np.column_stack([.7*gc+.6*fq,-.4*gc+.5*fq,.3*gc-.4*fq]);g=gc+fq
        for rho in RHOS:
            cov=(1-rho)*np.eye(3)+rho*np.ones((3,3));X=m+e@np.linalg.cholesky(cov).T;y=X@BETA+g+eps;base=np.column_stack([np.ones(N),X,h]);exact=np.column_stack([base,f])
            def add(name,S,res,scenario='matched'):
                b,se,fl,cond=res;err=b-BETA;rows.append((rep,scenario,rho,S,name,*b,*se,float(np.mean(err**2)),float(np.mean(np.abs(err)<=1.96*se)),int(np.all(np.abs(err)<=norm.ppf(1-.05/6)*se)),float(fl),float(cond)))
            add('classical',0,fit(base,y));add('exact',0,fit(exact,y,floor=1e-8))
            for S,(F,C) in draws.items():
                W=np.column_stack([base,F]);add('naive',S,fit(W,y));r=fit(W,y,C);add('corrected',S,r);add('ridge corrected',S,fit(W,y,C,ridge=.02))
                if rep<BOOT_R and rho in [0.,.95] and S in [8,32]:
                    ci,fr=bootstrap(W,y,C,brng);b,se,*_=r;lo,hi=ci;basiclo=2*b-hi;basichi=2*b-lo
                    for j in range(3):boots.append((rep,rho,S,j+1,b[j],se[j],int(abs(b[j]-BETA[j])<=1.96*se[j]),int(lo[j]<=BETA[j]<=hi[j]),int(basiclo[j]<=BETA[j]<=basichi[j]),hi[j]-lo[j],2*1.96*se[j],fr))
            Xm=X+alt[:,None]*np.array([.8,-.4,.5]);ym=Xm@BETA+g+alt+eps;bm=np.column_stack([np.ones(N),Xm,h]);F,C=draws[32]
            add('classical',0,fit(bm,ym),'shared omission');add('exact',0,fit(np.column_stack([bm,f]),ym,floor=1e-8),'shared omission');add('naive',32,fit(np.column_stack([bm,F]),ym),'shared omission');add('corrected',32,fit(np.column_stack([bm,F]),ym,C),'shared omission')
        if (rep+1)%50==0:print(rep+1,flush=True)
    cols=['rep','scenario','rho','shots','method','b1','b2','b3','se1','se2','se3','mse','coverage','joint_bonferroni','floor','condition'];df=pd.DataFrame(rows,columns=cols);df.to_csv(P/'vector_replicates.csv',index=False)
    for j in range(3):df[f'bias{j+1}']=df[f'b{j+1}']-BETA[j];df[f'mse{j+1}']=df[f'bias{j+1}']**2;df[f'cover{j+1}']=abs(df[f'bias{j+1}'])<=1.96*df[f'se{j+1}']
    df['floor_active']=df.floor>1e-10
    summary=df.groupby(['scenario','rho','shots','method']).agg(mse=('mse','mean'),mcse=('mse',lambda a:a.std(ddof=1)/np.sqrt(len(a))),coverage=('coverage','mean'),joint=('joint_bonferroni','mean'),floor_rate=('floor_active','mean'),condition=('condition','mean'),reps=('rep','count'),**{v:(v,'mean') for j in range(1,4) for v in [f'bias{j}',f'mse{j}',f'cover{j}']}).reset_index();summary.to_csv(P/'vector_summary.csv',index=False)
    d=df[(df.scenario=='matched')&df.method.isin(['naive','corrected','ridge corrected'])].pivot(index=['rep','rho','shots'],columns='method',values='mse').reset_index();d['cor_minus_naive']=d.corrected-d.naive;d['ridge_minus_cor']=d['ridge corrected']-d.corrected;d.groupby(['rho','shots'])[['cor_minus_naive','ridge_minus_cor']].agg(['mean','sem']).to_csv(P/'paired_summary.csv')
    b=pd.DataFrame(boots,columns=['rep','rho','shots','coefficient','beta','se','wald','percentile','basic','width_percentile','width_wald','bootstrap_floor_rate']);b.to_csv(P/'bootstrap_replicates.csv',index=False);b.groupby(['rho','shots','coefficient']).mean(numeric_only=True).reset_index().to_csv(P/'bootstrap_summary.csv',index=False)
if __name__=='__main__':run()
