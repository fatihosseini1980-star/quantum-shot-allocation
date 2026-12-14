import numpy as np,pandas as pd
from pathlib import Path
from pilot import circuit,classical
P=Path(__file__).parent

def measure(p,obs,S,rng):
    S=np.broadcast_to(S,(len(p),)).astype(int); c=rng.multinomial(S,p); f=(c@obs)/S[:,None]
    m=obs.shape[1]; second=(c@(obs[:,:,None]*obs[:,None,:]).reshape(len(obs),-1)).reshape(-1,m,m)/S[:,None,None]
    return f,(second-f[:,:,None]*f[:,None,:])/(S[:,None,None]-1)

def fit(x,y,h,f,C=None,floor=.002):
    w=np.column_stack([np.ones(len(y)),x,h,f]); n,d=w.shape; k=d-f.shape[1]; G=w.T@w/n; rhs=w.T@y/n
    if C is not None:G[k:,k:]-=C.mean(0)
    A=G[:2,:2]; B=G[:2,2:]; sch=G[2:,2:]-B.T@np.linalg.solve(A,B); v,U=np.linalg.eigh(sch); delta=np.maximum(floor-v,0); G[2:,2:]+=(U*delta)@U.T
    th=np.linalg.solve(G,rhs); score=w*(y-w@th)[:,None]
    if C is not None:score[:,k:]+=np.einsum('nij,j->ni',C,th[k:])
    b=np.linalg.solve(G,np.eye(d)[1]); se=(score@b).std(ddof=1)/np.sqrt(n)
    return th,se,b,delta.max(initial=0)

def alloc(a,c,B,lo=8):
    # Greedy exact discrete allocation. Use a threshold to safely preallocate all gains above it.
    n=len(a); S=np.full(n,lo,dtype=int)
    if np.max(a+c)<=0:
        S+=(B-n*lo)//n; S[:(B-n*lo)%n]+=1;return S
    def gain(s):return a/(s*(s+1))+2*c/((s-1)*s*(s+1))
    L=0.; U=float(max(gain(S)))
    for _ in range(32):
        t=(L+U)/2; low=np.full(n,lo); high=np.full(n,B+1)
        for _ in range(int(np.ceil(np.log2(B+1)))):
            mid=(low+high)//2; mask=gain(mid)>t;low=np.where(mask,mid+1,low);high=np.where(mask,high,mid)
        if low.sum()>B:L=t
        else:U=t;S=low
    import heapq
    hp=list(zip(-gain(S),range(n)));heapq.heapify(hp)
    for _ in range(B-int(S.sum())):
        _,i=heapq.heappop(hp); S[i]+=1; s=int(S[i]); heapq.heappush(hp,(-(a[i]/(s*(s+1))+2*c[i]/((s-1)*s*(s+1))),i))
    return S

def coeff(x,y,h,f,Sigma,th,b):
    w=np.column_stack([np.ones(len(x)),x,h,f]); m=f.shape[1]; bf=b[-m:]; g=th[-m:]; r=y-w@th; t=w@b; v=r[:,None]*bf-t[:,None]*g
    a=np.einsum('ni,nij,nj->n',v,Sigma,v); c=np.einsum('i,nij,j->n',bf,Sigma,bf)*np.einsum('i,nij,j->n',g,Sigma,g)+np.einsum('i,nij,j->n',bf,Sigma,g)**2
    return np.maximum(a,0),np.maximum(c,0)

def run(R=200):
    rng=np.random.default_rng(20261215); n=400; nt=400; q=4; rows=[]; hfun=lambda z:np.column_stack([np.sin(z),np.cos(z)])
    zcal=rng.uniform(-np.pi,np.pi,(20000,3)); _,_,fc=circuit(zcal,q); gam=np.linspace(1,.4,fc.shape[1])*(-1.)**np.arange(fc.shape[1]); gam/=np.std(fc@gam); center=np.mean(fc@gam)
    rw=rng.normal(size=(3,60)); rb=rng.uniform(0,2*np.pi,60)
    for r in range(R):
        z=rng.uniform(-np.pi,np.pi,(n+nt,3)); p,obs,f=circuit(z,q); h=hfun(z); H=h[:n]; F=f[:n]; p0=p[:n]; xnoise=rng.normal(size=n+nt); eps=rng.normal(size=n); fq=f@gam-center; gc=np.sin(z[:,0])+.6*np.cos(z[:,1]); alt=gc+.7*np.sin(z[:,0]*z[:,2]/2); fr=np.sqrt(2/60)*np.cos(z@rw+rb)
        for scen,g in [('mixed',gc+fq),('classical',alt),('quantum',fq)]:
            x=.9*g+xnoise; y=1.5*x[:n]+g[:n]+eps; xx=x[:n]; mu=1.5*x[n:]+g[n:]
            def add(name,B,th,se,h1,f1,stab=0,rmse_noisy=np.nan,obj=np.nan,smax=np.nan):
                pred=th[0]+th[1]*x[n:]+np.column_stack([h1,f1])@th[2:]; rows.append((r,scen,name,B,th[1],se,np.sqrt(np.mean((pred-mu)**2)),stab,rmse_noisy,obj,smax))
            empty=np.empty((n,0)); et=np.empty((nt,0))
            for name,ft in [('Fourier additive',h),('RFF ridge',fr)]:
                th=classical(xx,y,ft[:n]);add(name,0,th,np.nan,ft[n:],et)
            th,se,b,st=fit(xx,y,H,F,floor=1e-8);add('Hybrid exact',0,th,se,h[n:],f[n:],st)
            fp,Cp=measure(p0,obs,8,rng); tp,_,bp,_=fit(xx,y,H,fp,Cp,floor=.03); a,c=coeff(xx,y,H,fp,8*Cp,tp,bp)
            for B in [32,64]:
                Sa=alloc(a,c,n*(B-8));
                stest,_=measure(p[n:],obs,B,rng)
                for name,S,H0,H1,correct in [('Quantum corrected',B,empty,et,True),('Hybrid naive',B,H,h[n:],False),('Hybrid corrected full',B,H,h[n:],True),('Hybrid equal pilot',B-8,H,h[n:],True),('Hybrid adaptive',Sa,H,h[n:],True)]:
                    if name=='Hybrid naive': fh,Ch=measure(p0,obs,S,rng); save=(fh,Ch)
                    elif name=='Hybrid corrected full':fh,Ch=save
                    else:fh,Ch=measure(p0,obs,S,rng)
                    th,se,b,st=fit(xx,y,H0,fh,Ch if correct else None)
                    pred=th[0]+th[1]*x[n:]+np.column_stack([H1,stest])@th[2:]; noisy=np.sqrt(np.mean((pred-mu)**2))
                    obj=np.sum(a/np.asarray(S)+c/(np.asarray(S)*(np.asarray(S)-1))) if name in ['Hybrid equal pilot','Hybrid adaptive'] else np.nan
                    add(name,B,th,se,H1,f[n:],st,noisy,obj,np.max(S))
        if (r+1)%25==0:print(r+1,flush=True)
    df=pd.DataFrame(rows,columns=['rep','scenario','method','budget','beta','se','rmse_exact','floor','rmse_noisy','pilot_objective','max_shots']);df.to_csv(P/'hybrid_replicates.csv',index=False);df['err']=df.beta-1.5;df['sq']=df.err**2;df['coverage']=np.where(df.se.notna(),np.abs(df.err)<=1.96*df.se,np.nan);df['active']=df.floor>1e-10
    out=df.groupby(['scenario','method','budget']).agg(bias=('err','mean'),mse=('sq','mean'),coverage=('coverage','mean'),rmse_exact=('rmse_exact','mean'),rmse_noisy=('rmse_noisy','mean'),floor_rate=('active','mean'),pilot_objective=('pilot_objective','mean'),max_shots=('max_shots','mean')).reset_index();out.to_csv(P/'hybrid_summary.csv',index=False)
if __name__=='__main__':run()
