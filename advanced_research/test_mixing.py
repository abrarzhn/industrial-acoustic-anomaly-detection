import unittest
import torch
from advanced_research.mixing import rms_matched_mix

class MixingTests(unittest.TestCase):
 def test_component_gain_does_not_change_relative_mixture(self):
  t=torch.arange(1600)/16000.;x=torch.stack([torch.sin(t*1000),torch.cos(t*2000)])
  plan={'indices':torch.tensor([[0,1],[1,0]]),'weights':torch.tensor([[.7,.3],[.7,.3]])}
  a=rms_matched_mix(x,plan);y=x.clone();y[1]*=10;b=rms_matched_mix(y,plan)
  torch.testing.assert_close(a[0],b[0]);torch.testing.assert_close(a[1]*10,b[1])
 def test_silence_finite(self):
  x=torch.zeros(2,1600);p={'indices':torch.tensor([[0,1],[1,0]]),'weights':torch.full((2,2),.5)}
  y=rms_matched_mix(x,p);self.assertTrue(torch.isfinite(y).all());self.assertEqual(float(y.abs().sum()),0.)

if __name__=='__main__':unittest.main()
