"""Independent experiment on deterministic pooling of pilot and final corrected moments."""
import numpy as np,pandas as pd
from hybrid import measure,fit,alloc,coeff,P
from pilot import circuit

def pool(x,y,h,fp,Cp,ff,Cf,weight,floor=.002):
    n=len(y); wp=np.column_stack([np.ones(n),x,h,fp]); wf=np.column_stack([np.ones(n),x,h,ff]); k=wp.shape[1]-fp.shape[1]
    def moment(w,C):
        G=w.T@w/n;G[k:,k:]-=C.mean(0);return G,w.T@y/n
    Gp,rp=moment(wp,Cp);Gf,rf=moment(wf,Cf);G=weight*Gp+(1-weight)*Gf;rhs=weight*rp+(1-weight)*rf
    A=G[:2,:2]; B=G[:2,2:]; sch=G[2:,2:]-B.T@np.linalg.solve(A,B); v,U=np.linalg.eigh(sch); delta=np.maximum(floor-v,0);G[2:,2:]+=(U*delta)@U.T;th=np.linalg.solve(G,rhs)
    def score(w,C):
        s=w*(y-w@th)[:,None];s[:,k:]+=np.einsum('nij,j->ni',C,th[k:]);return s
    b=np.linalg.solve(G,np.eye(len(th))[1]); se=((weight*score(wp,Cp)+(1-weight)*score(wf,Cf))@b).std(ddof=1)/np.sqrt(n)
    return th,se

def run(R=200):
    rng=np.random.default_rng(20261216);n=400;q=4;rows=[];hf=lambda z:np.column_stack([np.sin(z),np.cos(z)])
    zcal=rng.uniform(-np.pi,np.pi,(20000,3));_,_,fc=circuit(zcal,q);g=np.linspace(1,.4,fc.shape[1])*(-1.)**np.arange(fc.shape[1]);g/=np.std(fc@g);center=np.mean(fc@g)
    for r in range(R):
        z=rng.uniform(-np.pi,np.pi,(n,3)); p,obs,f=circuit(z,q);h=hf(z);gc=np.sin(z[:,0])+.6*np.cos(z[:,1]);fq=f@g-center;eta=rng.normal(size=n);eps=rng.normal(size=n)
        for scen,nonlin in [('mixed',gc+fq),('quantum',fq)]:
            x=.9*nonlin+eta;y=1.5*x+nonlin+eps;fp,Cp=measure(p,obs,8,rng);tp,_,bp,_=fit(x,y,h,fp,Cp,floor=.03);a,c=coeff(x,y,h,fp,8*Cp,tp,bp)
            # oracle allocation conditional on known latent features, true regression and population-proxy bread
            w=np.column_stack([np.ones(n),x,h,f]); H=w.T@w/n;b=np.linalg.solve(H,np.eye(w.shape[1])[1]);theta=np.r_[-center,1.5,([1,0,0,0,.6,0] if scen=='mixed' else np.zeros(6)),g];m=f.shape[1];Sig=(p@(obs[:,:,None]*obs[:,None,:]).reshape(len(obs),-1)).reshape(n,m,m)-f[:,:,None]*f[:,None,:];ao,co=coeff(x,y,h,f,Sig,theta,b)
            for B in [32,64]:
                Sa=alloc(a,c,n*(B-8)); So=alloc(ao,co,n*B); 
                for name,S in [('full',B),('equal',B-8),('adaptive',Sa),('oracle',So)]:
                    ff,Cf=measure(p,obs,S,rng);th,se,*_=fit(x,y,h,ff,Cf); obj=np.sum(ao/np.asarray(S)+co/(np.asarray(S)*(np.asarray(S)-1)))
                    rows.append((r,scen,B,name,th[1],se,obj))
                    if name in ['equal','adaptive']:
                        th,se=pool(x,y,h,fp,Cp,ff,Cf,8/B);rows.append((r,scen,B,name+' pooled',th[1],se,(8/B)**2*np.sum(ao/8+co/56)+(1-8/B)**2*obj))
        if (r+1)%50==0:print(r+1,flush=True)
    df=pd.DataFrame(rows,columns=['rep','scenario','budget','method','beta','se','oracle_objective']);df.to_csv(P/'pool_replicates.csv',index=False);df['err']=df.beta-1.5;df['sq']=df.err**2;df['cover']=abs(df.err)<=1.96*df.se;df.groupby(['scenario','budget','method']).agg(bias=('err','mean'),mse=('sq','mean'),coverage=('cover','mean'),oracle_objective=('oracle_objective','mean')).reset_index().to_csv(P/'pool_summary.csv',index=False)
if __name__=='__main__':run()
