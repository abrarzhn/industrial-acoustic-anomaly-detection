import importlib.util,unittest
import numpy as np

class ScoringTests(unittest.TestCase):
 def module(self):
  self.assertIsNotNone(importlib.util.find_spec('competitive.scoring'),'score family not implemented')
  from competitive import scoring
  return scoring
 def test_cosine_neighbor_count_has_known_answer(self):
  m=self.module();r=m.neighbor_family(np.eye(2),np.array([[1.,0.]]),ks=[1,2])
  self.assertAlmostEqual(r['cosine_k1'][0],0.);self.assertAlmostEqual(r['cosine_k2'][0],.5)
 def test_normal_calibration_finite_and_cannot_fit_from_validation(self):
  m=self.module();center,scale=m.normal_location_scale(np.array([0.,1.,2.]),role='normal_calibration');self.assertAlmostEqual(center,1.);self.assertGreater(scale,0)
  with self.assertRaises(ValueError):m.normal_location_scale(np.array([0.,10.]),role='development')
  c,s=m.normal_location_scale(np.zeros(4),role='normal_calibration');self.assertTrue(np.isfinite(m.normalize(np.array([0.,100.]),c,s)).all())
 def test_gaussian_distance_uses_only_normal_fit_geometry(self):
  m=self.module();fit=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
  scores=m.gaussian_family(fit,np.array([[0.,0.],[5.,5.]]),components=[1])
  for key,value in scores.items():self.assertTrue(np.isfinite(value).all(),key);self.assertGreater(value[1],value[0],key)
 def test_normalized_single_score_preserves_auc_ranking(self):
  m=self.module();a=np.array([-1.,0.,1.,3.]);c,s=m.normal_location_scale(np.array([0.,1.,2.]),role='normal_calibration');b=m.normalize(a,c,s)
  self.assertTrue(np.array_equal(np.argsort(a),np.argsort(b)))
 def test_native_distance_retains_a_direction_removed_by_projection(self):
  m=self.module();self.assertTrue(hasattr(m,'native_family'));fit=np.array([[1.,0.],[1.1,0.],[.9,0.]])
  scores=m.native_family(fit,np.array([[1.,0.],[1.,2.]]))
  for key in ['native_cosine_k1','native_center_squared','native_diag_mahalanobis']:self.assertGreater(scores[key][1],scores[key][0],key)

if __name__=='__main__':unittest.main()
