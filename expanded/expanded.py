import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import itertools, numpy as np,pandas as pd
from sklearn.preprocessing import SplineTransformer
from sklearn.model_selection import GroupKFold
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
threadpool_limits(1)
P=Path(__file__).parent
D=pd.read_csv(P/'analysis_complete_cases.csv');D['logCRP']=np.log(D.LBXHSCRP.clip(lower=1e-6));D['logGlucose']=np.log(D.LBXGLU.clip(lower=1e-6));D['logInsulin']=np.log1p(D.LBXIN.clip(lower=0))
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

def run(name,cols,weight):
 req=['SEQN','BMI','Sex','HbA1c','SDMVSTRA','SDMVPSU',weight]+cols
 d=D.dropna(subset=req).copy();d=d[(d[weight]>0)&d.Sex.isin([1,2])].reset_index(drop=True);n=len(d);d[req].to_csv(P/f'cohort_{name}.csv',index=False)
 y=d.HbA1c.to_numpy();w=d[weight].to_numpy();x=np.c_[np.ones(n),(d.BMI.to_numpy()-30)/10,(d.Sex.to_numpy()==2).astype(float)]
 groups=(d.SDMVSTRA.astype(str)+'_'+d.SDMVPSU.astype(str)).to_numpy();ug=np.unique(groups)
 z=np.column_stack([np.pi*(2*np.clip((d[c].to_numpy()-ranges[c][0])/(ranges[c][1]-ranges[c][0]),0,1)-1) for c in cols]);dim=z.shape[1]
 probs=[circuit(z,*c) for c in CIRCS];exact=[a@O for a in probs]
 def draws(seed):
  rng=np.random.default_rng(seed);return [rng.multinomial(S,p)@O/S for p in probs]
 rng=np.random.default_rng(2026121401);freq=rng.normal(size=(dim,M));phase=rng.uniform(-np.pi,np.pi,M);rff=[np.cos(z@(freq*a/np.sqrt(dim))+phase) for a in [.5,1.5,3.]]
 def std(a,tr):
  mu=np.average(a[tr],axis=0,weights=w[tr]);sd=np.sqrt(np.average((a[tr]-mu)**2,axis=0,weights=w[tr]));return (a-mu)/np.maximum(sd,.1)
 def bases(tr,zz=z):
  b={'linear':std(zz,tr)}
  for k in [4,6]:
   f=SplineTransformer(n_knots=k,degree=3,include_bias=False,knots='uniform',extrapolation='constant').fit(zz[tr]).transform(zz);b['spline'+str(k)]=std(f,tr)
  b['pair']=std(np.c_[b['spline4'],*[zz[:,i]*zz[:,j] for i,j in itertools.combinations(range(zz.shape[1]),2)]],tr)
  return {k:np.c_[x,v] for k,v in b.items()}
 def loss(pred,te):return np.sum(w[te]*(y[te]-pred)**2)
 def simple(B,tr,lc):
  ww=w[tr]/w[tr].sum(); b=B[tr];G=b.T@(b*ww[:,None]);rhs=b.T@(ww*y[tr]);G[3:,3:]+=lc*np.eye(len(G)-3);return np.linalg.solve(G,rhs)
 # Profile the classical block and subtract within-shot covariance of mean.
 def moment(B,F,tr,lc,correct):
  ww=w[tr]/w[tr].sum();b=B[tr];f=F[tr];G=b.T@(b*ww[:,None]);G[3:,3:]+=lc*np.eye(len(G)-3);g=b.T@(f*ww[:,None]);H=f.T@(f*ww[:,None]);a=np.linalg.solve(G,b.T@(ww*y[tr]));T=np.linalg.solve(G,g);r=f.T@(ww*y[tr])-g.T@a
  if correct:
   v=np.r_[1,ww@f];H-=(v[xor]-H)/(S-1)
  H-=g.T@T;return a,T,(H+H.T)/2,r
 def sol(m,lq):
  a,T,H,r=m;e,U=np.linalg.eigh(H);g=U@((U.T@r)/np.maximum(e+lq,.002));return a-T@g,g
 def predict(B,F,t,te):return B[te]@t[0]+F[te]@t[1]
 def landmarks(tr):
  rng=np.random.default_rng(2026121407+int(tr[0])); centers=z[rng.choice(tr,M,replace=False)];dist=cdist(z,centers,'sqeuclidean')/dim
  return [np.exp(-dist*a) for a in [.1,.5,2.]]
 rows=[];settings=[];foldcoef=[]
 for split in range(5):
  perm=np.random.default_rng(2026121800+split).permutation(ug);outer=[(np.flatnonzero(~np.isin(groups,t)),np.flatnonzero(np.isin(groups,t))) for t in np.array_split(perm,5)];plans=[]
  for j,(tr,te) in enumerate(outer):
   inn=[(tr[a],tr[b]) for a,b in GroupKFold(3).split(z[tr],y[tr],groups[tr])];sc={};sr={};cache=[]
   for a,b in inn:
    bb=bases(a);br=bases(a,z[:,:3]);cache.append((a,b,bb,br))
    for key,B in bb.items():
     for lc in CLAM:sc[key,lc]=sc.get((key,lc),0)+loss(B[b]@simple(B,a,lc),b)
    for key,B in br.items():
     for lc in CLAM:sr[key,lc]=sr.get((key,lc),0)+loss(B[b]@simple(B,a,lc),b)
   hn,lc=min(sc,key=sc.get);hr,lr=min(sr,key=sr.get);sq={};sf={};sk={};base_loss=sc[hn,lc]
   for ii,(a,b,bb,br) in enumerate(cache):
    B=bb[hn];land=landmarks(a)
    for k,F in enumerate(rff):
     m=moment(B,F,a,lc,False)
     for lq in LAM:sf[k,lq]=sf.get((k,lq),0)+loss(predict(B,F,sol(m,lq),b),b)
    for k,F in enumerate(land):
     m=moment(B,F,a,lc,False)
     for lq in LAM:sk[k,lq]=sk.get((k,lq),0)+loss(predict(B,F,sol(m,lq),b),b)
    for r in range(2):
     batch=draws(8180000+split*10000+j*100+ii*2+r)
     for k,F in enumerate(batch):
      m=moment(B,F,a,lc,True)
      for lq in LAM:sq[k,lq]=sq.get((k,lq),0)+loss(predict(B,F,sol(m,lq),b),b)/2
   kq,lq=min(sq,key=sq.get);kf,lf=min(sf,key=sf.get);kk,lk=min(sk,key=sk.get)
   B=bases(tr)[hn];Br=bases(tr,z[:,:3])[hr];land=landmarks(tr)[kk];tc=simple(B,tr,lc);tred=simple(Br,tr,lr);tf=sol(moment(B,rff[kf],tr,lc,False),lf);tk=sol(moment(B,land,tr,lc,False),lk);tex=sol(moment(B,exact[kq],tr,lc,False),lq)
   qa=sq[kq,lq]<base_loss;fa=sf[kf,lf]<base_loss;ka=sk[kk,lk]<base_loss
   plans.append((tr,te,B,Br,tc,tred,tf,tk,tex,kq,lq,kf,land,qa,fa,ka,lc))
   settings.append(dict(cohort=name,split=split,fold=j,n_train=len(tr),n_test=len(te),basis=hn,lambda_c=lc,reduced_basis=hr,reduced_lambda=lr,circuit=str(CIRCS[kq]),lambda_q=lq,quantum_selected=qa,rff_scale=kf,lambda_rff=lf,rff_selected=fa,rbf_scale=kk,lambda_rbf=lk,rbf_selected=ka))
  for r in range(REPS):
   batch=draws(9123000+split*1000+r);pred={m:np.empty(n) for m in ['reduced classical','expanded classical','expanded RFF','expanded RBF','RFF optional','RBF optional','quantum naive','quantum corrected','quantum exact','quantum optional']};ds={m:[] for m in ['quantum naive','quantum corrected','quantum exact','quantum optional']}
   for j,(tr,te,B,Br,tc,tred,tf,tk,tex,kq,lq,kf,land,qa,fa,ka,lc) in enumerate(plans):
    F=batch[kq];tq=sol(moment(B,F,tr,lc,True),lq);tn=sol(moment(B,F,tr,lc,False),lq)
    pred['reduced classical'][te]=Br[te]@tred;pred['expanded classical'][te]=B[te]@tc;pred['expanded RFF'][te]=predict(B,rff[kf],tf,te);pred['expanded RBF'][te]=predict(B,land,tk,te)
    pred['RFF optional'][te]=pred['expanded RFF'][te] if fa else pred['expanded classical'][te];pred['RBF optional'][te]=pred['expanded RBF'][te] if ka else pred['expanded classical'][te]
    for m,t,A in [('quantum naive',tn,F),('quantum corrected',tq,F),('quantum exact',tex,exact[kq]),('quantum optional',tq if qa else (tc,np.zeros(M)),F)]:
     pred[m][te]=predict(B,A,t,te);ref=tc if m=='quantum optional' and not qa else tex[0];delta=np.array([(t[0][1]-ref[1])/10,t[0][2]-ref[2]]);ds[m].append(delta);foldcoef.append(dict(cohort=name,split=split,fold=j,batch=r,method=m,bmi=t[0][1]/10,sex=t[0][2],bmi_ref=ref[1]/10,sex_ref=ref[2]))
   for m,pr in pred.items():
    e=y-pr;delta=np.array(ds[m]) if m in ds else np.full((1,2),np.nan);rows.append(dict(cohort=name,n=n,split=split,batch=r,method=m,rmse=np.sqrt(np.average(e*e,weights=w)),mae=np.average(abs(e),weights=w),bmi_shot_mse=np.mean(delta[:,0]**2),sex_shot_mse=np.mean(delta[:,1]**2),bmi_signed=np.mean(delta[:,0]),sex_signed=np.mean(delta[:,1])))
  pd.DataFrame(rows).to_csv(P/f'replicates_{name}.csv',index=False);pd.DataFrame(settings).to_csv(P/f'settings_{name}.csv',index=False);pd.DataFrame(foldcoef).to_csv(P/f'coefficients_{name}.csv',index=False)
  print(name,n,'split',split, pd.DataFrame(rows).query('split==@split').groupby('method').rmse.mean().round(6).to_dict(),flush=True)
run('expanded',base+extra,'WTPH2YR');run('fasting',base+extra+fast,'WTSAF2YR')
