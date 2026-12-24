"""Normal-fit representation scores and independent normal calibration.

kNN, shrinkage Gaussian, PCA residuals, diagonal GMM and LOF are established
methods. These are controlled components, not claims of algorithmic invention.
"""
import numpy as np

def neighbor_family(fit,query,ks=(1,2,5,10,20,50)):
 fit=np.asarray(fit,dtype=np.float64);q=np.asarray(query,dtype=np.float64)
 if (np.linalg.norm(fit,axis=1)==0).any() or (np.linalg.norm(q,axis=1)==0).any():raise ValueError('Zero embedding')
 fit=fit/np.linalg.norm(fit,axis=1,keepdims=True);q=q/np.linalg.norm(q,axis=1,keepdims=True);d=np.maximum(0,1-q@fit.T);ordered=np.sort(d,axis=1)
 return {f'cosine_k{k}':ordered[:,:k].mean(1) for k in ks if k<=len(fit)}

def native_family(fit,query):
 """Full-dimensional support scores; do not discard faults via PCA first."""
 x=np.asarray(fit,dtype=np.float64);q=np.asarray(query,dtype=np.float64);center=x.mean(0);variance=x.var(0);floor=max(float(np.median(variance))*1e-3,1e-10)
 return {**{'native_'+k:v for k,v in neighbor_family(x,q,ks=(1,5,20)).items()},'native_center_squared':np.square(q-center).sum(1),'native_diag_mahalanobis':(np.square(q-center)/np.maximum(variance,floor)).sum(1)}

def gaussian_family(fit,query,components=(1,2,4),neighbor_limit=None):
 from sklearn.covariance import LedoitWolf
 from sklearn.mixture import GaussianMixture
 x=np.asarray(fit,dtype=np.float64);q=np.asarray(query,dtype=np.float64);mean=x.mean(0);center=x-mean;query_center=q-mean;cov=center.T@center/len(x);values,vectors=np.linalg.eigh(cov);projection=query_center@vectors;scale=max(float(np.trace(cov)/len(mean)),1e-10);result={'center_squared':np.square(query_center).sum(1)}
 for shrink in [.01,.1,.5]:result[f'mahalanobis_shrink{shrink:g}']=(np.square(projection)/(values*(1-shrink)+scale*shrink+1e-12)).sum(1)
 lw=LedoitWolf().fit(x);result['mahalanobis_ledoitwolf']=lw.mahalanobis(q)
 for n in [8,16,32,64,96]:
  if n<len(mean):result[f'pca_residual{n}']=np.square(projection[:,:len(mean)-n]).sum(1)
 # Whitened distances retain local support while compensating anisotropy.
 denom=np.sqrt(np.maximum(values*.9+scale*.1,1e-12));whiten_fit=(center@vectors)/denom;whiten_query=projection/denom
 if neighbor_limit and len(whiten_fit)>neighbor_limit:whiten_fit=whiten_fit[np.sort(np.random.default_rng(42).choice(len(whiten_fit),neighbor_limit,replace=False))]
 d=np.maximum(0,np.square(whiten_query).sum(1)[:,None]+np.square(whiten_fit).sum(1)[None]-2*whiten_query@whiten_fit.T);limit=min(20,d.shape[1]);ordered=np.sort(np.partition(d,limit-1,axis=1)[:,:limit],axis=1)
 for k in [1,5,20]:
  if k<=len(whiten_fit):result[f'whitened_knn{k}']=ordered[:,:k].mean(1)
 for k in components:
  if k<=len(x):
   gmm=GaussianMixture(n_components=k,covariance_type='diag',reg_covar=1e-6,max_iter=100,n_init=1,random_state=42).fit(x);result[f'gmm_diag{k}']=-gmm.score_samples(q)
 if any(not np.isfinite(v).all() for v in result.values()):raise FloatingPointError('Nonfinite normal-fit score')
 return result

def normal_location_scale(normal,role):
 if role!='normal_calibration':raise ValueError('Score normalization may fit only reserved normal calibration')
 x=np.asarray(normal,dtype=float)
 if len(x)<2 or not np.isfinite(x).all():raise ValueError('Invalid normal calibration')
 return float(x.mean()),max(float(x.std(ddof=1)),1e-6*max(1.,float(np.abs(x).mean())))

def normalize(values,center,scale):
 return (np.asarray(values,dtype=float)-center)/scale
