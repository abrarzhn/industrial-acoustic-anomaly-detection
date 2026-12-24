import math,unittest
import numpy as np
import torch
from advanced_research.losses import ratio_logits,ratio_loss,dominance_loss,mix_plan,apply_mix,nearest_distance

class PaperMathTests(unittest.TestCase):
 def test_manual_binary_probability(self):
  # Target probability .8, dominant ratio .75: -.75log(.8)-.25log(.2).
  z=torch.tensor([[math.log(4.),0.]],dtype=torch.double)
  value=ratio_loss(z,torch.tensor([0]),torch.tensor([.75],dtype=torch.double))
  self.assertAlmostEqual(value.item(),-.75*math.log(.8)-.25*math.log(.2),places=12)
 def test_margin_endpoints_and_effective_angle(self):
  c=torch.tensor([[.3,-.2],[.6,.1]],dtype=torch.double);y=torch.tensor([0,1])
  lam=torch.tensor([1.,0.],dtype=torch.double)
  out=ratio_logits(c,y,lam,margin=.4,scale=30)
  self.assertAlmostEqual(out[0,0].item(),30*math.cos(math.acos(.3)+.4),places=10)
  self.assertAlmostEqual(out[1,1].item(),3.,places=10)
  l=.7;t=math.acos(.3);m=.4
  effective=math.atan2(l*math.sin(m),1-l+l*math.cos(m));g=math.sqrt(1-2*l*(1-l)*(1-math.cos(m)))
  x=ratio_logits(c[:1],y[:1],torch.tensor([l],dtype=torch.double))
  self.assertAlmostEqual(x[0,0].item(),30*g*math.cos(t+effective),places=10)
 def test_manual_contrastive_uniform(self):
  z=torch.zeros(4,2,dtype=torch.double);labels=torch.tensor([0,0,1,1])
  self.assertAlmostEqual(dominance_loss(z,labels).item(),math.log(3),places=12)
 def test_no_positive_is_zero_with_gradient(self):
  z=torch.randn(3,4,dtype=torch.double,requires_grad=True)
  loss=dominance_loss(z,torch.arange(3));loss.backward()
  self.assertEqual(loss.item(),0.);self.assertTrue(torch.isfinite(z.grad).all())
 def test_mixing_same_class_mass_and_distinct_partners(self):
  labels=torch.tensor([0,0,1,1,2,2]);p=mix_plan(labels,np.random.default_rng(42))
  for i,(ix,a) in enumerate(zip(p['indices'],p['weights'])):
   chosen=ix[a>0];self.assertEqual(int(chosen[0]),i);self.assertEqual(len(chosen),len(set(chosen.tolist())))
   self.assertGreaterEqual(float(a[0]),float(a.max())-1e-7)
   expected=float(a[labels[ix]==labels[i]].sum());self.assertAlmostEqual(float(p['ratio'][i]),expected,places=6)
  w=torch.arange(6*10,dtype=torch.float).reshape(6,10)
  got=apply_mix(w,p);expected=(w[p['indices']]*p['weights'][:,:,None]).sum(1)
  torch.testing.assert_close(got,expected)
 def test_extreme_logits_finite(self):
  logits=torch.tensor([[10000.,-10000.],[-10000.,10000.]],requires_grad=True)
  loss=ratio_loss(logits,torch.tensor([0,0]),torch.tensor([1.,.5]));loss.backward()
  self.assertTrue(torch.isfinite(loss));self.assertTrue(torch.isfinite(logits.grad).all())
 def test_gradient_check(self):
  c=(torch.rand(4,3,dtype=torch.double)*1.6-.8).requires_grad_();y=torch.tensor([0,0,1,1]);r=torch.tensor([.5,.7,.8,1.],dtype=torch.double)
  self.assertTrue(torch.autograd.gradcheck(lambda q:ratio_loss(ratio_logits(q,y,r),y,r),(c,)))
 def test_single_class_rejected(self):
  with self.assertRaises(ValueError):ratio_loss(torch.zeros(2,1),torch.zeros(2,dtype=torch.long),torch.ones(2))
 def test_same_class_mass_cannot_round_above_one(self):
  from advanced_research.train import sample_indices
  rng=np.random.default_rng(20042);pools=[torch.arange(10)+k*10 for k in range(7)]
  for step in range(1,70):
   _,y=sample_indices(pools,42,step);p=mix_plan(y,rng)
   self.assertTrue(bool((p['ratio']<=1).all()),'ratio bound at step'+str(step))
   ratio_logits(torch.full((64,7),.3),y,p['ratio'])
 def test_nearest_score_direction(self):
  q=torch.tensor([[1.,0.],[0.,-1.]]);bank=torch.tensor([[1.,0.],[0.,1.]])
  torch.testing.assert_close(nearest_distance(q,bank),torch.tensor([0.,1.]))

if __name__=='__main__':unittest.main()
