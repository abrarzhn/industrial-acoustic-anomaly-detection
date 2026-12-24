"""Exact PCM16 cache for inference; frozen first160000-sample contract."""
import hashlib,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
import torch

def load_inference_pcm(rows):
 bank=np.empty((len(rows),160000),dtype=np.int16)
 def read(pair):
  i,r=pair;raw=Path(r['storage_path']).read_bytes()
  if hashlib.sha256(raw).hexdigest()!=r['sha256']:raise ValueError('Waveform bytes differ from pinned manifest')
  with sf.SoundFile(io.BytesIO(raw)) as f:
   if f.samplerate!=16000 or f.channels!=1 or f.frames<160000 or f.subtype!='PCM_16':raise ValueError('Need mono16kPCM16 with at least160000samples')
   bank[i]=f.read(frames=160000,dtype='int16')
 with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(read,enumerate(rows)))
 return torch.from_numpy(bank)
