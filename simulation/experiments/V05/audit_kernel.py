"""Independent numerical check of the weighted covariance correction."""
import numpy as np
from scipy.spatial.distance import cdist
from pilot import circuit
rng=np.random.default_rng(1405); n=10; S=8; B=40000
z=rng.uniform(-np.pi,np.pi,(n,3)); p,obs,phi=circuit(z,2)
K=np.exp(-cdist(z,z,'sqeuclidean')/(2*.8**2)); P=np.eye(n)-np.ones((n,n))/n; Kc=P@K@P; lam=.01; R=P-Kc@np.linalg.solve(Kc+n*lam*np.eye(n),np.eye(n)); R=(R+R.T)/2
q=obs.shape[1]; outer=(obs[:,:,None]*obs[:,None,:]).reshape(len(obs),-1)
counts=np.stack([rng.multinomial(S,pi,size=B) for pi in p],axis=1); F=(counts@obs)/S; C=((counts@outer).reshape(B,n,q,q)/S-F[:,:,:,None]*F[:,:,None,:])/(S-1)
G=np.einsum('bni,nm,bmj->bij',F,R,F)/n; corr=G-np.einsum('n,bnij->bij',R.diagonal(),C)/n
truth=phi.T@R@phi/n
err0=np.linalg.norm(G.mean(0)-truth); err1=np.linalg.norm(corr.mean(0)-truth); maxmc=np.max(np.abs(corr.mean(0)-truth)/(corr.std(0,ddof=1)/np.sqrt(B)))
print(f'B={B}, n={n}, shots={S}, q=2');print(f'Uncorrected Gram error (Frobenius): {err0:.8f}');print(f'Corrected Gram error (Frobenius): {err1:.8f}');print(f'Maximum absolute standardized Monte Carlo discrepancy: {maxmc:.4f}');print('Corrected Gram vs latent Gram (averages):');print(corr.mean(0));print(truth)
assert maxmc < 5
