import unittest
import numpy as np
from advanced_research.acoustics import describe

class AcousticTests(unittest.TestCase):
 def test_tone_has_less_entropy_than_noise(self):
  t=np.arange(16000)/16000.;tone=np.sin(2*np.pi*1000*t);noise=np.random.default_rng(42).normal(size=len(t))
  a,b=describe(tone),describe(noise)
  self.assertLess(a['spectral_entropy'],b['spectral_entropy'])
  self.assertGreater(a['band_500_2000'],.99)
  self.assertLess(a['spectral_flatness'],b['spectral_flatness'])
 def test_gain_invariance_and_rms(self):
  x=np.random.default_rng(43).normal(size=16000);a,b=describe(x),describe(x*2)
  self.assertAlmostEqual(b['rms']/a['rms'],2.,places=7)
  for k in ['spectral_entropy','spectral_flatness','spectral_flux','envelope_cv','kurtosis']:
   self.assertAlmostEqual(a[k],b[k],places=6)
 def test_silence_finite(self):
  d=describe(np.zeros(16000));self.assertTrue(all(np.isfinite(v) for v in d.values()));self.assertEqual(d['rms'],0.)

if __name__=='__main__':unittest.main()
