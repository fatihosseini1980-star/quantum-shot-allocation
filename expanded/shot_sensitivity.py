"""Frozen-setting paired finite-shot sensitivity, same cohort/PSU partitions as original Table 9."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import itertools,ast,sys
import numpy as np,pandas as pd
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits
threadpool_limits(1)
P=Path(__file__).parent
exec((P/'expanded.py').read_text().split('def run(name,cols,weight):')[0])
SVALUES=[32,128,512,1024]; R=8
name=sys.argv[1]; split=int(sys.argv[2]); cols=base+extra+(fast if name=='fasting' else []); weight='WTSAF2YR' if name=='fasting' else 'WTPH2YR'
d=pd.read_csv(P/f'cohort_{name}.csv'); y=d.HbA1c.to_numpy();w=d[weight].to_numpy();n=len(d)
x=np.c_[np.ones(n),(d.BMI.to_numpy()-30)/10,(d.Sex.to_numpy()==2).astype(float)]
groups=(d.SDMVSTRA.astype(str)+'_'+d.SDMVPSU.astype(str)).to_numpy();ug=np.unique(groups)
z=np.column_stack([np.pi*(2*np.clip((d[c].to_numpy()-ranges[c][0])/(ranges[c][1]-ranges[c][0]),0,1)-1) for c in cols]);dim=z.shape[1]
settings=pd.read_csv(P/f'settings_{name}.csv').query('split==@split');circuits=sorted(set(ast.literal_eval(s) for s in settings.circuit)); probs={c:circuit(z,*c) for c in circuits}; exact={c:a@O for c,a in probs.items()}
def std(a,tr):
 mu=np.average(a[tr],axis=0,weights=w[tr]);sd=np.sqrt(np.average((a[tr]-mu)**2,axis=0,weights=w[tr]));return (a-mu)/np.maximum(sd,.1)
def basis(tr,key):
 if key=='linear':return np.c_[x,std(z,tr)]
 k=6 if key=='spline6' else 4
 f=std(SplineTransformer(n_knots=k,degree=3,include_bias=False,knots='uniform',extrapolation='constant').fit(z[tr]).transform(z),tr)
 if key=='pair':f=std(np.c_[f,*[z[:,i]*z[:,j] for i,j in itertools.combinations(range(dim),2)]],tr)
 return np.c_[x,f]
perm=np.random.default_rng(2026121800+split).permutation(ug);outer=[(np.flatnonzero(~np.isin(groups,t)),np.flatnonzero(np.isin(groups,t))) for t in np.array_split(perm,5)];plans=[]
for fold,(tr,te) in enumerate(outer):
 s=settings.query('fold==@fold').iloc[0];c=ast.literal_eval(s.circuit);B=basis(tr,s.basis);ww=w[tr]/w[tr].sum(); b=B[tr];G=b.T@(b*ww[:,None]);G[3:,3:]+=s.lambda_c*np.eye(len(G)-3);Gi=np.linalg.inv(G);a=Gi@(b.T@(ww*y[tr]));
 def calc(F,cor,S,tr=tr,b=b,ww=ww,Gi=Gi,a=a,lq=s.lambda_q):
  f=F[tr];g=b.T@(f*ww[:,None]);H=f.T@(f*ww[:,None]);T=Gi@g;r=f.T@(ww*y[tr])-g.T@a
  if cor: H-=(np.r_[1,ww@f][xor]-H)/(S-1)
  H-=g.T@T;e,U=np.linalg.eigh((H+H.T)/2); gam=U@((U.T@r)/np.maximum(e+lq,.002));return a-T@gam,gam
 ref=calc(exact[c],False,1024);plans.append((tr,te,B,c,calc,ref))
rows=[];coef=[]
for S in SVALUES:
 for r in range(R):
  rng=np.random.default_rng(72830000+1000000*(name=='fasting')+10000*split+100*S+r);F={c:rng.multinomial(S,p)@O/S for c,p in probs.items()}
  for method,cor in [('Naive',False),('Corrected',True)]:
   pr=np.empty(n); dd=[]
   for fold,(tr,te,B,c,calc,ref) in enumerate(plans):
    t=calc(F[c],cor,S);pr[te]=B[te]@t[0]+F[c][te]@t[1];delta=np.array([(t[0][1]-ref[0][1])/10,t[0][2]-ref[0][2]]);dd.append(delta);coef.append(dict(cohort=name,split=split,fold=fold,shots=S,batch=r,method=method,bmi=t[0][1]/10,sex=t[0][2],bmi_ref=ref[0][1]/10,sex_ref=ref[0][2]))
   delta=np.array(dd);err=y-pr;rows.append(dict(cohort=name,split=split,shots=S,batch=r,method=method,rmse=np.sqrt(np.average(err**2,weights=w)),mae=np.average(abs(err),weights=w),bmi_mse=np.mean(delta[:,0]**2),sex_mse=np.mean(delta[:,1]**2),bmi_signed=delta[:,0].mean(),sex_signed=delta[:,1].mean()))
pd.DataFrame(rows).to_csv(P/f'shot_sensitivity_{name}_{split}.csv',index=False);pd.DataFrame(coef).to_csv(P/f'shot_coefficients_{name}_{split}.csv',index=False)
