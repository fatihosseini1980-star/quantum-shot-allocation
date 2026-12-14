import numpy as np,pandas as pd
from pathlib import Path
from pilot import circuit
from hybrid import measure,fit
P=Path(__file__).parent
LAM=np.array([.001,.005,.02,.08,.32])
def moment(F,C,Y):
    n=len(F); G=F.T@F/n; rhs=F.T@Y/n
    if C is not None:G[-C.shape[1]:,-C.shape[1]:]-=C.mean(0)
    return G,rhs
def ridge_path(G,rhs):
    a=G[0,1:]; H=G[1:,1:]-np.outer(a,a); v,U=np.linalg.eigh(H); V=U.T@(rhs[1:]-a[:,None]*rhs[0]); slope=np.einsum('ij,jkl->ikl',U,V[:,:,None]/(np.maximum(v,0)[:,None,None]+LAM));return np.concatenate([(rhs[0,:,None]-np.einsum('i,ijk->jk',a,slope))[None,:,:],slope],axis=0)
def nuisance(F,C,Y,tr):
    cut=len(tr)*3//4; a,b=tr[:cut],tr[cut:]; G,r=moment(F[a],None if C is None else C[a],Y[a]); Gv,rv=moment(F[b],None if C is None else C[b],Y[b]); t=ridge_path(G,r); risk=np.sum(t*(np.einsum('ij,jkl->ikl',Gv,t)-2*rv[:,:,None]),axis=0); choices=np.argmin(risk,axis=1); G,r=moment(F[tr],None if C is None else C[tr],Y[tr]); t=ridge_path(G,r);return t[:,np.arange(2),choices]
def dml(F,C,Y,folds,Fexact=None,truth=None):
    n=len(Y); a=np.empty(n); b=np.empty(n); ca=np.zeros(n); cb=np.zeros(n); pred=np.empty_like(Y)
    for k in range(3):
        te=folds==k; tr=np.flatnonzero(~te); t=nuisance(F,C,Y,tr); v=Y[te]-F[te]@t; a[te]=v[:,0]; b[te]=v[:,1];pred[te]=(F if Fexact is None else Fexact)[te]@t
        if C is not None:
            h=t[-C.shape[1]:,0]; j=t[-C.shape[1]:,1];ca[te]=np.einsum('i,nij,j->n',h,C[te],h);cb[te]=np.einsum('i,nij,j->n',h,C[te],j)
    out=[]
    for correct in ([True,False] if C is not None else [False]):
        den=a*a-(ca if correct else 0); num=a*b-(cb if correct else 0); D=den.mean(); beta=num.mean()/D if D>1e-8 else np.nan; se=np.std(num-beta*den,ddof=1)/np.sqrt(n)/D if D>1e-8 else np.nan;out.append((beta,se,D,*np.sqrt(np.mean((pred-truth)**2,axis=0))))
    return out
def run(R=200,shared_only=False):
    rng=np.random.default_rng(2026121803); q=4; rows=[]
    zcal=rng.uniform(-np.pi,np.pi,(20000,3));_,_,fc=circuit(zcal,q); gam=np.linspace(1,.4,fc.shape[1])*(-1.)**np.arange(fc.shape[1]);gam/=np.std(fc@gam); center=np.mean(fc@gam)
    rw=rng.normal(size=(3,48))*.65; rb=rng.uniform(0,2*np.pi,48)
    for n in [400,1000]:
        for rep in range(R):
            z=rng.uniform(-np.pi,np.pi,(n,3));p,obs,f=circuit(z,q);h=np.column_stack([np.ones(n),np.sin(z),np.cos(z)]);rff=np.sqrt(2/48)*np.cos(z@rw+rb);hc=np.column_stack([h,rff]);fq=f@gam-center; gc=np.sin(z[:,0])+.6*np.cos(z[:,1]); alt=.7*np.sin(z[:,0]*z[:,2]/2); altm=.6*np.cos(z[:,0]*z[:,1]/2); v=rng.normal(size=n);eps=rng.normal(size=n);folds=rng.permutation(np.arange(n)%3);sh={S:measure(p,obs,S,rng) for S in [32,128]}
            for scen,m,g in ([('shared_omission',.7*gc+.9*alt,gc+alt)] if shared_only else [('mixed',.7*gc+.6*fq,gc+fq),('smooth',.7*gc+altm,gc+alt),('one_nuisance',.7*gc,gc+alt)]):
                x=m+v;y=1.5*x+g+eps;Y=np.column_stack([x,y]);truth=np.column_stack([m,1.5*m+g]);
                def add(method,S,res):rows.append((n,rep,scen,method,S,*res))
                for name,F in [('DML additive',h),('DML flexible classical',hc),('DML hybrid exact',np.column_stack([hc,f]))]:add(name,0,dml(F,None,Y,folds,truth=truth)[0])
                b0=np.mean(v*(y-truth[:,1]))/np.mean(v*v);se=np.std(v*(y-truth[:,1]-b0*v),ddof=1)/np.sqrt(n)/np.mean(v*v);add('Oracle nuisance',0,(b0,se,np.mean(v*v),0,0))
                for S,(fs,C) in sh.items():
                    for label,H in [('compact',h),('flexible',hc)]:
                        F=np.column_stack([H,fs]);F0=np.column_stack([H,f]);co,na=dml(F,C,Y,folds,F0,truth);add('DML '+label+' corrected',S,co);add('DML '+label+' uncorrected score',S,na)
                    th,se,_,_=fit(x,y,h[:,1:],fs,C);add('V02 corrected',S,(th[1],se,np.nan,np.nan,np.nan))
            if (rep+1)%50==0:print(n,rep+1,flush=True)
    df=pd.DataFrame(rows,columns=['n','rep','scenario','method','shots','beta','se','denominator','rmse_m','rmse_l']);df.to_csv(P/('shared_replicates.csv' if shared_only else 'orthogonal_replicates.csv'),index=False);df['err']=df.beta-1.5;df['sq']=df.err**2;df['cover']=np.where(df.beta.notna(),np.abs(df.err)<=1.96*df.se,np.nan);df['fail']=df.beta.isna();out=df.groupby(['n','scenario','method','shots']).agg(bias=('err','mean'),mse=('sq','mean'),coverage=('cover','mean'),mean_se=('se','mean'),rmse_m=('rmse_m','mean'),rmse_l=('rmse_l','mean'),failure=('fail','mean'),reps=('rep','count')).reset_index();out.to_csv(P/('shared_summary.csv' if shared_only else 'orthogonal_summary.csv'),index=False)
if __name__=='__main__':
    import sys
    run(shared_only='--shared' in sys.argv)
