"""BC-learning-inspired RMS balancing control, not a novel audio mixing rule.

Tokozume et al., arXiv:1711.10282v2, section3.2.1, already addresses
level-dependent mixing. This simple multi-component control matches component
RMS to the anchor; it is not their A-weighted recipe or a perceptual oracle.
"""
import torch

def rms_matched_mix(waveforms,plan):
 rms=waveforms.square().mean(1).sqrt().clamp_min(1e-6)
 ix=plan['indices'].to(waveforms.device);a=plan['weights'].to(waveforms.device,dtype=waveforms.dtype)
 normalized=waveforms/rms[:,None]
 return (normalized[ix]*a[:,:,None]).sum(1)*rms[:,None]
