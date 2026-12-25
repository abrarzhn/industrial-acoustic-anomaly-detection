import json,tempfile,unittest
from pathlib import Path
from anomaly_detection.splits import sha_file

class PolicyBindingTests(unittest.TestCase):
 def test_reordered_or_different_pool_cannot_reuse_selection_indices(self):
  from competitive.policy import policy_guard
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d);(folder/'pool.npz').write_bytes(b'original');candidate={'name':'model/score','representation_checkpoint_sha256':'checkpoint'};meta={'candidates':[candidate]};(folder/'metadata.json').write_text(json.dumps(meta));policy={'pool_npz_sha256':sha_file(folder/'pool.npz'),'pool_metadata_sha256':sha_file(folder/'metadata.json'),'policy':{'fan':{'global_candidate_indices':[0],'candidates':[candidate]}}};policy_guard(policy,folder,meta)
   with self.assertRaises(ValueError):policy_guard(policy,folder,{'candidates':[dict(candidate,name='other/score')]})
   (folder/'pool.npz').write_bytes(b'reordered')
   with self.assertRaises(ValueError):policy_guard(policy,folder,meta)

if __name__=='__main__':unittest.main()
