"""Normal-only descriptive acoustics; no fault labels or physical-state inference."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from anomaly_detection.splits import sha_file

def describe(w,sr=16000):
 x=np.asarray(w,dtype=np.float64)
 if x.ndim!=1 or len(x)<1536 or sr!=16000 or not np.isfinite(x).all():raise ValueError('Expected finite mono16k waveform with at least 1536 samples')
 rms=float(np.sqrt(np.mean(x*x)));frames=np.lib.stride_tricks.sliding_window_view(x,1024)[::512]
 power=np.abs(np.fft.rfft(frames*np.hanning(1024),axis=1))**2
 ps=power.mean(0);p=(ps+1e-30)/(ps.sum()+len(ps)*1e-30)
 entropy=float(-(p*np.log(p)).sum()/np.log(len(p)))
 flat=float(np.exp(np.log(ps+1e-30).mean())/(ps.mean()+1e-30))
 spectral=power/(power.sum(1,keepdims=True)+1e-30)
 flux=float(np.mean(np.sqrt(np.square(np.diff(spectral,axis=0)).sum(1))))
 env=np.sqrt(np.mean(np.lib.stride_tricks.sliding_window_view(x,320)[::160]**2,axis=1))
 e=env-env.mean();acf=np.fft.irfft(np.abs(np.fft.rfft(e,n=2*len(e)))**2)[:len(e)]
 periodicity=float(max(0,acf[5:min(201,len(acf))].max()/acf[0])) if acf[0]>1e-25 else 0.
 center=x-x.mean();variance=np.mean(center**2)
 kurt=float(np.mean(center**4)/(variance**2+1e-30))
 f=np.fft.rfftfreq(1024,1/sr)
 result=dict(rms=rms,spectral_entropy=entropy,spectral_flatness=flat,spectral_flux=flux,envelope_cv=float(env.std()/(env.mean()+1e-30)),envelope_periodicity=periodicity,kurtosis=kurt,peak_spectral_fraction=float(p.max()))
 for lo,hi in [(0,500),(500,2000),(2000,4000),(4000,8001)]:result[f'band_{lo}_{hi if hi!=8001 else 8000}']=float(p[(f>=lo)&(f<hi)].sum())
 return result

def write_csv(path,rows):
 with path.open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def run(a):
 import soundfile as sf
 started=time.monotonic();s=json.loads(a.partition.read_text());a.out.mkdir(parents=True,exist_ok=False)
 if sha_file(a.partition)!='8dcbeea9790679ee2f1229a1b5d38477646bf987a9d71313afd6747bb2692017':raise ValueError('Partition changed')
 rows=[]
 for key in sorted(s['id_map']):
  fit=sorted([r for r in s['full_normal'] if r['key']==key],key=lambda r:r['sha256'])[:a.per_id]
  for r in fit:
   if '/train/normal_' not in r['relative_path'] or sha_file(Path(r['storage_path']))!=r['sha256']:raise ValueError('Invalid fit audio')
   w,sr=sf.read(r['storage_path'],frames=160000,dtype='float32')
   rows.append(dict(machine_type=r['machine_type'],machine_id=r['machine_id'],sha256=r['sha256'],**describe(w,sr)))
  print(json.dumps(dict(machine_id=key,processed=len(rows))),flush=True)
 keys=list(rows[0])[3:];write_csv(a.out/'normal_fit_attributes.csv',rows);summaries=[]
 for group in ['machine_type','machine_id_pair']:
  grouping={}
  for row in rows:key=row['machine_type'] if group=='machine_type' else row['machine_type']+'/'+row['machine_id'];grouping.setdefault(key,[]).append(row)
  for name,rs in grouping.items():
   for k in keys:
    x=np.array([r[k] for r in rs]);summaries.append(dict(level=group,group=name,attribute=k,n=len(x),mean=float(x.mean()),std=float(x.std(ddof=1)),median=float(np.median(x)),q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75))))
 write_csv(a.out/'attribute_summary.csv',summaries)
 (a.out/'receipt.json').write_text(json.dumps(dict(status='PASS',recordings=len(rows),sampling='first64perID sorted by fit-file SHA256',fit_only=True,partition_sha256=sha_file(a.partition),seconds=time.monotonic()-started,source_sha256=sha_file(Path(__file__)),limitations=['No clean source/noise decomposition;true SNR not identifiable','No RPM/load/session labels in supplied2020 manifests','Descriptive association,not physical causal mechanism','Hash-balanced subsample,not all31383 fit normals']),indent=2))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 selected=['spectral_entropy','envelope_cv','envelope_periodicity','spectral_flux','kurtosis','band_0_500'];types=sorted(set(r['machine_type'] for r in rows));fig,ax=plt.subplots(2,3,figsize=(12,6),layout='constrained')
 for axis,k in zip(ax.flat,selected):
  axis.boxplot([[r[k] for r in rows if r['machine_type']==t] for t in types],tick_labels=types,showfliers=False);axis.set_title(k.replace('_',' '));axis.tick_params(axis='x',rotation=35)
 fig.suptitle('Normal fit recordings only:64 per machine ID; descriptive acoustic attributes');fig.savefig(a.out/'normal_acoustic_attributes.png',dpi=180);fig.savefig(a.out/'normal_acoustic_attributes.pdf');plt.close(fig)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--partition',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--per-id',type=int,default=64);run(p.parse_args())
