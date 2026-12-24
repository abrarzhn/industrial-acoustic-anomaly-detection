import hashlib,tempfile,unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from advanced_research.audio import load_inference_pcm

class InferenceAudioTests(unittest.TestCase):
 def test_matches_frozen_first160000_samples_for_long_test_clip(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'normal_id_00_0.wav';x=np.arange(160123,dtype=np.int16);sf.write(p,x,16000,subtype='PCM_16')
   rows=[{'storage_path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}]
   actual=load_inference_pcm(rows);self.assertTrue(np.array_equal(actual.numpy()[0],x[:160000]))
 def test_short_audio_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'normal_id_00_0.wav';sf.write(p,np.zeros(100,dtype=np.int16),16000,subtype='PCM_16')
   with self.assertRaises(ValueError):load_inference_pcm([{'storage_path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}])
 def test_changed_bytes_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.wav';sf.write(p,np.zeros(160000,dtype=np.int16),16000,subtype='PCM_16')
   with self.assertRaises(ValueError):load_inference_pcm([{'storage_path':str(p),'sha256':'0'*64}])

if __name__=='__main__':unittest.main()
