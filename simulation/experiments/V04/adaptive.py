import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import eigh
from pathlib import Path
from pilot import circuit
from hybrid import measure
import heapq
def alloc(a,c,B,lo=4):
    a=a.tolist();c=c.tolist(); n=len(a); S=[lo]*n
    if max(a)+max(c)==0:return np.full(n,B//n,dtype=int)
    def gain(i,s):return a[i]/(s*(s+1))+2*c[i]/((s-1)*s*(s+1))
    h=[(-gain(i,lo),i) for i in range(n)];heapq.heapify(h)
    for _ in range(B-n*lo):
        _,i=h[0];S[i]+=1;heapq.heapreplace(h,(-gain(i,S[i]),i))
    return np.array(S)
P=Path(__file__).parent
LAM=np.array([.001,.01,.1]); WEIGHTS=[0,.25,1,4,16]
def dictionary(z,land):
    out=[np.ones((len(z),1)), np.sin(z)/np.sqrt(6),np.cos(z)/np.sqrt(6)]
    for bw in [.65,1.8]:
        K=np.exp(-cdist(land,land,'sqeuclidean')/(2*bw*bw)); v,U=eigh(K); W=U/np.sqrt(np.maximum(v,1e-8));out.append(np.exp(-cdist(z,land,'sqeuclidean')/(2*bw*bw))@W/np.sqrt(2))
    return np.column_stack(out)
def moments(H,F,C,Y,idx):
    W=np.column_stack([H[idx],F[idx]]); G=W.T@W/len(idx); r=W.T@Y[idx]/len(idx); q=F.shape[1];G[-q:,-q:]-=C[idx].mean(0);return G,r

def paths(G,r,k):
    a=G[0,1:]; H=G[1:,1:]-np.outer(a,a); R=r[1:]-a[:,None]*r[0]; d=len(a); out=[]; labels=[]
    for w in WEIGHTS:
        ids=np.arange(k-1 if w==0 else d); scale=np.ones(len(ids));scale[k-1:]=np.sqrt(w); A=H[np.ix_(ids,ids)]*scale[:,None]*scale[None,:]; v,U=eigh(A,check_finite=False); Q=U.T@(R[ids]*scale[:,None]); coef=np.einsum('ij,jtl->itl',U,Q[:,:,None]/(np.maximum(v,0)[:,None,None]+LAM)); coef*=scale[:,None,None]; T=np.zeros((d+1,2,len(LAM)));T[1+ids]=coef;T[0]=r[0,:,None]-np.einsum('i,itl->tl',a,T[1:]);out.append(T);labels.extend([(w,l) for l in LAM])
    return np.concatenate(out,axis=2),labels

def fits(H,F,C,Y,tr):
    split=int(.75*len(tr));a,b=tr[:split],tr[split:];k=H.shape[1];G,r=moments(H,F,C,Y,a);Gv,rv=moments(H,F,C,Y,b);T,labels=paths(G,r,k); risk=np.sum(T*(np.einsum('ij,jtl->itl',Gv,T)-2*rv[:,:,None]),axis=0);G,r=moments(H,F,C,Y,tr);T,labels=paths(G,r,k);out={}
    for name,ids in [('classical',np.arange(3)),('fixed hybrid',np.arange(6,9)),('adaptive hybrid',np.arange(len(labels)))]:
        sel=ids[np.argmin(risk[:,ids],axis=1)];out[name]=(T[:,np.arange(2),sel],np.array([labels[i][0] for i in sel]))
    return out

def scores(H,F,C,Y,T):
    u,v=(Y-np.column_stack([H,F])@T).T;a,b=T[-F.shape[1]:].T;ca=np.einsum('i,nij,j->n',a,C,a);cb=np.einsum('i,nij,j->n',a,C,b);return u*v-cb,u*u-ca

def estimate(num,den):
    D=den.mean();b=num.mean()/D if D>1e-8 else np.nan;se=(num-b*den).std(ddof=1)/np.sqrt(len(num))/D if D>1e-8 else np.nan;return b,se

def noise(p,obs,eta):
    q=4;bits=(np.arange(2**q)[:,None]>>np.arange(q))&1;dist=np.rint(cdist(bits,bits,'hamming')*q).astype(int);Pflip=eta**dist*(1-eta)**(q-dist);atten=(1-2*eta)**np.r_[np.ones(q),np.full(q-1,2)];return p@Pflip,obs/atten

def ac(H,F,Sig,Y,T,beta):
    a,b=T[-F.shape[1]:].T;d=b-beta*a;u,v=(Y-np.column_stack([H,F])@T).T;t=(v-beta*u)[:,None]*a+u[:,None]*d;A=np.einsum('ni,nij,nj->n',t,Sig,t);D=np.einsum('i,nij,j->n',a,Sig,a)*np.einsum('i,nij,j->n',d,Sig,d)+np.einsum('i,nij,j->n',a,Sig,d)**2;return np.maximum(A,0),np.maximum(D,0)
def run(R=100):
    rng=np.random.default_rng(20261222);land=rng.uniform(-np.pi,np.pi,(24,3)); zcal=rng.uniform(-np.pi,np.pi,(16000,3));_,_,fc=circuit(zcal,4);g=np.linspace(1,.4,7)*(-1.)**np.arange(7);g/=np.std(fc@g); center=(fc@g).mean();rows=[];allocrows=[]
    offset=int(__import__("os").environ.get("SEED_OFFSET",0))
    if offset:rng=np.random.default_rng(20261222+offset)
    for rep in range(offset,offset+R):
        n=600;z=rng.uniform(-np.pi,np.pi,(n,3));p,obs,f=circuit(z,4);H=dictionary(z,land);fq=f@g-center;gc=np.sin(z[:,0])+.6*np.cos(z[:,1]);alt=.7*np.sin(z[:,0]*z[:,2]/2); eta=rng.normal(size=n);eps=rng.normal(size=n);fold=rng.permutation(np.arange(n)%3); perm=rng.permutation(n);tr,te=perm[:300],perm[300:];dist=cdist(z[te],z[tr],'sqeuclidean');near=np.argpartition(dist,24,axis=1)[:,:25]
        for e in [0,.05]:
            pp,oo=noise(p,obs,e); F,C=measure(pp,oo,32,rng)
            for scen,m,gg in [('mixed',.7*gc+.6*fq,gc+fq),('smooth',.7*gc+.6*np.cos(z[:,0]*z[:,1]/2),gc+alt),('shared omission',.7*gc+.9*alt,gc+alt)]:
                x=m+eta;y=1.5*x+gg+eps;Y=np.column_stack([x,y]);truth=np.column_stack([m,1.5*m+gg]); allscore={name:[np.zeros(n),np.zeros(n),[],[]] for name in ['classical','fixed hybrid','adaptive hybrid']}
                for k in range(3):
                    test=np.flatnonzero(fold==k); train=rng.permutation(np.flatnonzero(fold!=k))
                    for name,(T,w) in fits(H,F,C,Y,train).items():
                        a,b=scores(H[test],F[test],C[test],Y[test],T);s=allscore[name];s[0][test]=a;s[1][test]=b;s[2].extend(w);s[3].extend((np.column_stack([H[test],f[test]])@T-truth[test])**2)
                for name,(a,b,w,err) in allscore.items():
                    bh,se=estimate(a,b);rows.append((rep,e,scen,name,bh,se,np.mean(np.array(w)==0),*np.sqrt(np.mean(err,axis=0))))
                if e==0:
                    T,w=fits(H,F,C,Y,tr)['adaptive hybrid'];Q=F.shape[1];bn,bd=scores(H[tr],F[tr],C[tr],Y[tr],T);bpilot=estimate(bn,bd)[0];bpilot=np.clip(bpilot,-5,5) if np.isfinite(bpilot) else 0.
                    fn=F[tr][near];cn=C[tr][near];mu=fn.mean(1);sig=(32*cn+fn[:,:,:,None]*fn[:,:,None,:]-cn).mean(1)-mu[:,:,None]*mu[:,None,:]; val,U=np.linalg.eigh(sig);sig=(U*np.maximum(val,0)[:,None,:])@U.transpose(0,2,1);A,D=ac(H[te],mu,sig,Y[te],T,bpilot)
                    Sg=(p[te]@(obs[:,:,None]*obs[:,None,:]).reshape(len(obs),-1)).reshape(-1,Q,Q)-f[te,:,None]*f[te,None,:];Ao,Do=ac(H[te],f[te],Sg,Y[te],T,bpilot)
                    for B in [16,32]:
                        for name,S in [('uniform',np.full(len(te),B)),('adaptive',alloc(A,D,len(te)*B,lo=4)),('oracle',alloc(Ao,Do,len(te)*B,lo=4))]:
                            fe,ce=measure(p[te],obs,S,rng);num,den=scores(H[te],fe,ce,Y[te],T);bh,se=estimate(num,den);allocrows.append((rep,scen,B,name,bh,se,np.sum(Ao/S+Do/(S*(S-1))),int(S.sum()+32*len(tr)),int(S.min()),int(S.max())))
        if (rep+1)%10==0:print(rep+1,flush=True)
    df=pd.DataFrame(rows,columns=['rep','readout','scenario','method','beta','se','zero_fraction','rmse_m','rmse_l']);df.to_csv(P/'adaptive_replicates.csv',index=False);summ(df,['readout','scenario','method'],['zero_fraction','rmse_m','rmse_l']).to_csv(P/'adaptive_summary.csv',index=False)
    df=pd.DataFrame(allocrows,columns=['rep','scenario','budget','method','beta','se','objective','total_shots','min_shots','max_shots']);df.to_csv(P/'allocation_replicates.csv',index=False);summ(df,['scenario','budget','method'],['objective','total_shots','min_shots','max_shots']).to_csv(P/'allocation_summary.csv',index=False)
def summ(df,keys,extra):
    df=df.copy();df['err']=df.beta-1.5;df['sq']=df.err**2;df['cover']=np.where(df.beta.notna(),np.abs(df.err)<=1.96*df.se,np.nan);df['fail']=df.beta.isna();return df.groupby(keys).agg(bias=('err','mean'),mse=('sq','mean'),coverage=('cover','mean'),failure=('fail','mean'),reps=('rep','count'),**{v:(v,'mean') for v in extra}).reset_index()
if __name__=='__main__':
 import sys;run(int(sys.argv[1]) if len(sys.argv)>1 else 100)
