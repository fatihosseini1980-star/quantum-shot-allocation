import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import itertools,numpy as np,pandas as pd
from sklearn.preprocessing import SplineTransformer, PolynomialFeatures
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
threadpool_limits(1)
P=Path(__file__).parent
base=['Age','HDL','SBP'];extra=['DBP','logCRP','BMXWAIST','LBXTC','LBXVIDMS'];fast=['logGlucose','logInsulin']
ranges=dict(zip(base+extra+fast,[(20,80),(20,140),(70,220),(40,120),(-3,4),(60,160),(100,320),(20,160),(np.log(60),np.log(350)),(0,5.5)]));lam=[.0002,.002,.02,.2,1.,2.]
rows=[];settings=[]
for name,cols,weight in [('expanded',base+extra,'WTPH2YR'),('fasting',base+extra+fast,'WTSAF2YR')]:
 d=pd.read_csv(P/f'cohort_{name}.csv') if (P/f'cohort_{name}.csv').exists() else pd.read_csv(P/'analysis_complete_cases.csv').assign(logCRP=lambda t:np.log(t.LBXHSCRP.clip(lower=1e-6)),logGlucose=lambda t:np.log(t.LBXGLU.clip(lower=1e-6)),logInsulin=lambda t:np.log1p(t.LBXIN.clip(lower=0))).dropna(subset=['SEQN','BMI','Sex','HbA1c','SDMVSTRA','SDMVPSU',weight]+cols).query(f'{weight}>0 and Sex in [1,2]').reset_index(drop=True)
 n=len(d);y=d.HbA1c.to_numpy();w=d[weight].to_numpy();x=np.c_[np.ones(n),(d.BMI.to_numpy()-30)/10,(d.Sex.to_numpy()==2).astype(float)]
 groups=(d.SDMVSTRA.astype(str)+'_'+d.SDMVPSU.astype(str)).to_numpy();ug=np.unique(groups);z=np.column_stack([np.pi*(2*np.clip((d[c].to_numpy()-ranges[c][0])/(ranges[c][1]-ranges[c][0]),0,1)-1) for c in cols]);dim=z.shape[1]
 poly=PolynomialFeatures(3,include_bias=False).fit_transform(z/np.pi)
 def std(a,tr):
  mu=np.average(a[tr],axis=0,weights=w[tr]);sd=np.sqrt(np.average((a[tr]-mu)**2,axis=0,weights=w[tr]));return (a-mu)/np.maximum(sd,.1)
 def bases(tr):
  out={'linear':std(z,tr)}
  for k in [4,6]:
   f=SplineTransformer(n_knots=k,degree=3,include_bias=False,knots='uniform',extrapolation='constant').fit(z[tr]).transform(z);out['spline'+str(k)]=std(f,tr)
  out['pair']=std(np.c_[out['spline4'],*[z[:,i]*z[:,j] for i,j in itertools.combinations(range(dim),2)]],tr)
  out['cubic']=std(np.c_[out['spline4'],poly],tr)
  # Three smooth marginal basis columns per covariate, all pairwise tensor products.
  m=out['spline4'].reshape(n,dim,-1)[:,:,:3];pairs=np.concatenate([(m[:,i,:,None]*m[:,j,None,:]).reshape(n,-1) for i,j in itertools.combinations(range(dim),2)],axis=1);out['tensor']=std(np.c_[out['spline4'],pairs],tr)
  return {k:np.c_[x,v] for k,v in out.items()}
 def prof(B,tr):
  ww=w[tr]/w[tr].sum();a=B[tr,:3];h=B[tr,3:];G=a.T@(a*ww[:,None]);g=a.T@(h*ww[:,None]);T=np.linalg.solve(G,g);b=np.linalg.solve(G,a.T@(ww*y[tr]));H=h.T@(h*ww[:,None])-g.T@T;r=h.T@(ww*y[tr])-g.T@b;e,U=np.linalg.eigh((H+H.T)/2);return b,T,e,U,U.T@r
 def fit(m,l):
  b,T,e,U,r=m;g=U@(r/np.maximum(e+l,.002));return np.r_[b-T@g,g]
 for split in range(5):
  perm=np.random.default_rng(2026121800+split).permutation(ug);outer=[(np.flatnonzero(~np.isin(groups,t)),np.flatnonzero(np.isin(groups,t))) for t in np.array_split(perm,5)];pred=np.empty(n)
  for j,(tr,te) in enumerate(outer):
   sc={}
   for a,b in [(tr[a],tr[b]) for a,b in GroupKFold(3).split(z[tr],y[tr],groups[tr])]:
    for key,B in bases(a).items():
     m=prof(B,a)
     for l in lam:sc[key,l]=sc.get((key,l),0)+np.sum(w[b]*(y[b]-B[b]@fit(m,l))**2)
   hn,lc=min(sc,key=sc.get);B=bases(tr)[hn];pred[te]=B[te]@fit(prof(B,tr),lc);settings.append(dict(cohort=name,split=split,fold=j,basis=hn,lambda_c=lc))
  e=y-pred;rows.append(dict(cohort=name,n=n,split=split,method='rich classical sensitivity',rmse=np.sqrt(np.average(e*e,weights=w)),mae=np.average(abs(e),weights=w)));pd.DataFrame(rows).to_csv(P/'classical_sensitivity.csv',index=False);pd.DataFrame(settings).to_csv(P/'classical_sensitivity_settings.csv',index=False);print(rows[-1],flush=True)
