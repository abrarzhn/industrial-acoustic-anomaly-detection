"""Bind a selected policy to the exact immutable candidate pool."""
from anomaly_detection.splits import sha_file

def policy_guard(policy,pool,metadata):
 if policy.get('pool_npz_sha256')!=sha_file(pool/'pool.npz') or policy.get('pool_metadata_sha256')!=sha_file(pool/'metadata.json'):raise ValueError('Selected policy belongs to a different/changed pool')
 for choice in policy['policy'].values():
  if len(choice['global_candidate_indices'])!=len(choice['candidates']):raise ValueError('Policy component count mismatch')
  for i,c in zip(choice['global_candidate_indices'],choice['candidates']):
   if i<0 or i>=len(metadata['candidates']) or metadata['candidates'][i]!=c:raise ValueError('Selected component identity/order changed')
