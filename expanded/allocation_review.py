"""Table 10 re-evaluation plus four allocation controls. Based on the supplied allocation_real.py and expanded.py. Settings are frozen. Use python allocation_review.py SPLIT, SPLIT=0,...,4."""
"""Pilot-informed, fixed-budget conditional shot-risk comparison, expanded NHANES.
All training fits use exactly 1024 shots/subject on average; held-out features fixed and shared.
Pilot 256, fresh budget 768*n; deterministic pooling avoids selection-dependent raw pooling.
First-order approximate allocation of two standardized contrast variances; no oracle inputs in allocation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import itertools,ast,sys,numpy as np,pandas as pd
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits
threadpool_limits(1)
P=Path(__file__).parent
base=['Age','HDL','SBP'];extra=['DBP','logCRP','BMXWAIST','LBXTC','LBXVIDMS'];fast=['logGlucose','logInsulin']
ranges=dict(zip(base+extra+fast,[(20,80),(20,140),(70,220),(40,120),(-3,4),(60,160),(100,320),(20,160),(np.log(60),np.log(350)),(0,5.5)]))
CIRCS=[(.25,2),(.55,3),(1.,3)];LAM=[.0002,.002,.02,.2];CLAM=[.002,.02,.2];S=1024;REPS=10
q=6;idx=np.arange(64);bits=(idx[:,None]>>np.arange(q))&1;parity=1-2*((bits@bits.T)%2);O=parity[:,1:].astype(float);xor=np.bitwise_xor(np.arange(1,64)[:,None],np.arange(1,64)[None,:]);M=63

def circuit(z,scale,depth):
 n,d=z.shape;a=np.zeros((n,64));a[:,0]=1
 for l in range(depth):
  for j in range(q):
   t=scale*((1+.15*l)*z[:,(j+q*l)%d]+.25*z[:,(j+q*l+1)%d])+.43*(j+1)+.29*l
   lo=idx[bits[:,j]==0];hi=lo+(1<<j);u=a[:,lo].copy();v=a[:,hi].copy();c=np.cos(t/2)[:,None];s=np.sin(t/2)[:,None];a[:,lo]=c*u-s*v;a[:,hi]=s*u+c*v
  if l<depth-1:
   for j in range(q-1):a*=1-2*bits[:,j]*bits[:,j+1]
 p=a*a;p/=p.sum(1,keepdims=True);return p


sp=int(sys.argv[1]); R=60; S=1024; pilot=256; fresh=768; alpha=pilot/S; minfresh=256
name='expanded';d=pd.read_csv(P/'cohort_expanded.csv');y=d.HbA1c.to_numpy();w=d.WTPH2YR.to_numpy();n=len(d);x=np.c_[np.ones(n),(d.BMI.to_numpy()-30)/10,(d.Sex.to_numpy()==2).astype(float)]
groups=(d.SDMVSTRA.astype(str)+'_'+d.SDMVPSU.astype(str)).to_numpy();ug=np.unique(groups);cols=base+extra;dim=len(cols)
z=np.column_stack([np.pi*(2*np.clip((d[c].to_numpy()-ranges[c][0])/(ranges[c][1]-ranges[c][0]),0,1)-1) for c in cols]);settings=pd.read_csv(P/'settings_expanded.csv').query('split==@sp');circuits=sorted(set(ast.literal_eval(s) for s in settings.circuit));probs={c:circuit(z,*c) for c in circuits}
def std(a,tr):
 mu=np.average(a[tr],axis=0,weights=w[tr]);sd=np.sqrt(np.average((a[tr]-mu)**2,axis=0,weights=w[tr]));return (a-mu)/np.maximum(sd,.1)
def basis(tr,key):
 if key=='linear':return np.c_[x,std(z,tr)]
 k=6 if key=='spline6' else 4;f=std(SplineTransformer(n_knots=k,degree=3,include_bias=False,knots='uniform',extrapolation='constant').fit(z[tr]).transform(z),tr)
 if key=='pair':f=std(np.c_[f,*[z[:,i]*z[:,j] for i,j in itertools.combinations(range(dim),2)]],tr)
 return np.c_[x,f]
def allocate(a):
 # bounded continuous first-order optimum, integer rounding, exact total.
 a=np.maximum(a,1e-20); u=np.sqrt(a); lo=0.;hi=fresh/np.mean(u)*100
 for _ in range(50):
  mid=(lo+hi)/2; v=np.maximum(minfresh,mid*u)
  if v.sum()>fresh*len(a):hi=mid
  else:lo=mid
 v=np.maximum(minfresh,lo*u); out=np.floor(v).astype(int); rem=fresh*len(a)-out.sum();out[np.argsort(-(v-out))[:rem]]+=1;assert out.sum()==fresh*len(a) and out.min()>=minfresh;return out
perm=np.random.default_rng(2026121800+sp).permutation(ug);outer=[(np.flatnonzero(~np.isin(groups,t)),np.flatnonzero(np.isin(groups,t))) for t in np.array_split(perm,5)];preds={};rows=[];coefs=[];allocrows=[]
for fold,(tr,te) in enumerate(outer):
 s=settings.query('fold==@fold').iloc[0];c=ast.literal_eval(s.circuit);p=probs[c];pp=p[tr];B=basis(tr,s.basis);b=B[tr];ww=w[tr]/w[tr].sum();Y=y[tr];G=b.T@(b*ww[:,None]);G[3:,3:]+=s.lambda_c*np.eye(len(G)-3);Gi=np.linalg.inv(G);a=Gi@(b.T@(ww*Y));lq=s.lambda_q
 def moments(F,S,cor=True):
  g=b.T@(F*ww[:,None]); H=F.T@(F*ww[:,None]); rhs=F.T@(ww*Y)
  if cor:
   v=ww/(np.broadcast_to(S,len(tr))-1); H-=np.r_[v.sum(),v@F][xor]-F.T@(F*v[:,None])
  return g,H,rhs
 def fit(m):
  g,H,rhs=m;T=Gi@g;J=H-g.T@T;e,U=np.linalg.eigh((J+J.T)/2);inv=(U/np.maximum(e+lq,.002))@U.T;gam=inv@(rhs-g.T@a);return a-T@gam,gam,T,inv
 def mix(m1,m2):return tuple(alpha*i+(1-alpha)*j for i,j in zip(m1,m2))
 ex=pp@O;ref=fit(moments(ex,S,False));
 for r in range(R):
  rng=np.random.default_rng(99260000+sp*10000+fold*100+r); counts=rng.multinomial(pilot,pp);f0=counts@O/pilot;mp=moments(f0,pilot);tp=fit(mp);u,gam,T,inv=tp
  # Inverse regularized Hessian contrast directions for BMI/10 & sex.
  E=np.eye(len(G))[:,[1,2]];kq=-inv@T.T@E;kc=Gi@E-T@kq
  res=Y-b@u-f0@gam; t=b@kc+f0@kq
  # Pilot empirical variances over jointly measured bit strings. Sum of normalized first-order proxies.
  A=[]
  for j in range(2):
   v=res[:,None]*(O@kq[:,j])[None,:]-t[:,j,None]*(O@gam)[None,:];ph=counts/pilot;mu=(v*ph).sum(1); av=(ph*(v-mu[:,None])**2).sum(1)*pilot/(pilot-1)*ww**2;A.append(av)
  comb=sum(av/max(av.sum(),1e-20) for av in A);ss=allocate(comb)
  c1=rng.multinomial(fresh,pp);fu=c1@O/fresh;ca=rng.multinomial(ss,pp);fa=ca@O/ss[:,None];full=(counts+c1)@O/S
  fits={'Naive uniform':fit(moments(full,S,False)),'Corrected uniform':fit(moments(full,S,True)),'Corrected pooled uniform':fit(mix(mp,moments(fu,fresh))),'Corrected adaptive':fit(mix(mp,moments(fa,ss)))}
  test=rng.multinomial(S,p[te])@O/S
  # Extra draws from independent streams preserve all original random sequences.
  for k,key in enumerate(['Pooled weights only','Single stage weights only','Single stage classical proxy','Pooled classical proxy']):
   rr=np.random.default_rng(59127000+10000*sp+100*fold+r+100000*k)
   rc=Y-b@a
   tc=b@Gi[:,[1,2]]
   proxy=.5*(rc**2/np.mean(rc**2)+np.mean(tc**2/np.mean(tc**2,axis=0),axis=1))
   if k in [0,3]:
    sw=allocate(ww**2 if k==0 else ww**2*proxy)
    assert sw.sum()==768*len(tr) and sw.min()>=256
    fw=rr.multinomial(sw,pp)@O/sw[:,None]
    fits[key]=fit(mix(mp,moments(fw,sw)))
   else:
    fresh=1024;minfresh=512
    if k==1:
     sw=allocate(ww**2)
    else:
     # Pre-measurement comparator: equal importance for standardized residual and leverage.
     sw=allocate(ww**2*proxy)
    fresh=768;minfresh=256
    assert sw.sum()==1024*len(tr) and sw.min()>=512
    fw=rr.multinomial(sw,pp)@O/sw[:,None]
    fits[key]=fit(moments(fw,sw))
  for meth,fitv in fits.items():
   uu,gg,*_=fitv;pred=B[te]@uu+test@gg;err=y[te]-pred;di=(uu[1]-ref[0][1])/10;dj=uu[2]-ref[0][2];coefs.append(dict(split=sp,fold=fold,batch=r,method=meth,bmi_delta=di,sex_delta=dj,bmi=uu[1]/10,sex=uu[2],bmi_ref=ref[0][1]/10,sex_ref=ref[0][2],sse=np.sum(w[te]*err**2),sae=np.sum(w[te]*abs(err)),weight=w[te].sum()))
  allocrows.append(dict(split=sp,fold=fold,batch=r,n_train=len(tr),shots=pilot*len(tr)+ss.sum(),min_shots=pilot+ss.min(),max_shots=pilot+ss.max(),proxy_ratio=(comb/ss).sum()/(comb/fresh).sum()))
pd.DataFrame(coefs).to_csv(P/f'review_coefs_{sp}.csv',index=False);pd.DataFrame(allocrows).to_csv(P/f'review_design_{sp}.csv',index=False)
