import numpy as np, pandas as pd
from sklearn.preprocessing import SplineTransformer
from pathlib import Path
P=Path(__file__).parent

def circuit(z,q):
    n=len(z); d=2**q; idx=np.arange(d); bits=(idx[:,None]>>np.arange(q))&1
    a=np.zeros((n,d)); a[:,0]=1
    for layer in range(3):
        for j in range(q):
            theta=(1+0.35*layer)*z[:,j%3]+0.43*(j+1)+0.29*layer
            if layer==1: theta=theta+0.65*z[:,(j+1)%3]
            c=np.cos(theta/2)[:,None]; s=np.sin(theta/2)[:,None]
            lo=idx[bits[:,j]==0]; hi=lo+(1<<j)
            u=a[:,lo].copy(); v=a[:,hi].copy(); a[:,lo]=c*u-s*v; a[:,hi]=s*u+c*v
        if layer<2:
            phase=np.ones(d)
            for j in range(q-1): phase*=1-2*bits[:,j]*bits[:,j+1]
            a*=phase
    p=a*a; p/=p.sum(1,keepdims=True)
    signs=1-2*bits; obs=np.column_stack([signs,signs[:,:-1]*signs[:,1:]])
    return p,obs,p@obs

def measure(p,obs,S,rng):
    c=rng.multinomial(S,p); f=(c@obs)/S
    second=(c@((obs[:,:,None]*obs[:,None,:]).reshape(len(obs),-1))).reshape(len(p),obs.shape[1],-1)/S
    return f,(second-f[:,:,None]*f[:,None,:])/(S-1)

def fit(x,y,f,cov=None,floor=0.002):
    n=len(y); w=np.column_stack([np.ones(n),x,f]); G=w.T@w/n; h=w.T@y/n
    if cov is not None: G[2:,2:]-=cov.mean(0)
    A=G[:2,:2]; B=G[:2,2:]; C=G[2:,2:]-B.T@np.linalg.solve(A,B)
    v,U=np.linalg.eigh(C); delta=np.maximum(floor-v,0); G[2:,2:]+=(U*delta)@U.T
    theta=np.linalg.solve(G,h); res=y-w@theta; score=w*res[:,None]
    if cov is not None: score[:,2:]+=np.einsum('nij,j->ni',cov,theta[2:])
    b=np.linalg.solve(G,np.eye(len(theta))[1]); se=(score@b).std(ddof=1)/np.sqrt(n)
    return theta,se,float(delta.max())

def classical(x,y,ft):
    n=len(y); w=np.column_stack([np.ones(n),x]); Q=np.linalg.qr(w)[0]; F=ft-Q@(Q.T@ft); yy=y-Q@(Q.T@y)
    U,s,V=np.linalg.svd(F,full_matrices=False); uy=U.T@yy; ss=s*s
    best=None
    for lam in [0.001,0.01,0.1,1,10,100]:
        shrink=ss/(ss+lam); rss=np.sum(yy**2)-np.sum((2*shrink-shrink**2)*uy**2); gcv=rss/(n-2-shrink.sum())**2
        if best is None or gcv<best[0]: best=(gcv,lam)
    gam=V.T@((s/(ss+best[1]))*uy); beta=np.linalg.lstsq(w,y-ft@gam,rcond=None)[0]; return np.r_[beta,gam]

def run(R=200):
    rng=np.random.default_rng(20261214); n=300; nt=400; rows=[]
    zcal=rng.uniform(-np.pi,np.pi,(10000,3)); rffw=rng.normal(size=(3,60)); rffb=rng.uniform(0,2*np.pi,60)
    for q in [2,4,6]:
        _,_,fc=circuit(zcal,q); gam=np.linspace(1,.4,fc.shape[1])*(-1.)**np.arange(fc.shape[1]); gam/=np.std(fc@gam)
        center=np.mean(fc@gam)
        for r in range(R):
            z=rng.uniform(-np.pi,np.pi,(n+nt,3)); p,obs,f=circuit(z,q)
            smooth=np.sin(z[:,0])+0.6*np.cos(z[:,1])+0.5*np.sin(z[:,0]*z[:,2]/2)
            fs=SplineTransformer(n_knots=6,degree=3,include_bias=False).fit(z[:n]).transform(z)
            fr=np.sqrt(2/60)*np.cos(z@rffw+rffb)
            for scen,g in [('matched',f@gam-center),('smooth',smooth)]:
                x=0.9*g+rng.normal(size=n+nt); mu=1.5*x+g; y=mu[:n]+rng.normal(size=n)
                def add(method,S,theta,se,ft,stabil=0):
                    pred=theta[0]+theta[1]*x[n:]+ft@theta[2:]
                    rows.append((q,r,scen,method,S,theta[1],se,np.sqrt(np.mean((pred-mu[n:])**2)),stabil))
                for name,F in [('Spline',fs),('RFF',fr)]:
                    th=classical(x[:n],y,F[:n]); add(name,0,th,np.nan,F[n:])
                th,se,st=fit(x[:n],y,f[:n],floor=0.00001); add('Exact quantum',0,th,se,f[n:],st)
                for S in [32,128,512]:
                    fh,cov=measure(p[:n],obs,S,rng); ftest,_=measure(p[n:],obs,S,rng)
                    for name,cv in [('Naive',None),('Corrected',cov)]:
                        th,se,st=fit(x[:n],y,fh,cv)
                        add(name,S,th,se,f[n:],st)
                        add(name+' finite test',S,th,se,ftest,st)
        print('finished',q,flush=True)
    df=pd.DataFrame(rows,columns=['q','rep','scenario','method','shots','beta','se','rmse_mu','stabilization']); df.to_csv(P/'replicates.csv',index=False)
    df['error']=df.beta-1.5; df['sq']=df.error**2; df['coverage']=np.where(df.se.notna(),np.abs(df.error)<=1.96*df.se,np.nan); df['active']=df.stabilization>1e-10
    out=df.groupby(['q','scenario','method','shots']).agg(bias=('error','mean'),mse=('sq','mean'),coverage=('coverage','mean'),rmse_mu=('rmse_mu','mean'),floor_rate=('active','mean')).reset_index(); out.to_csv(P/'summary.csv',index=False)
if __name__=='__main__': run()
