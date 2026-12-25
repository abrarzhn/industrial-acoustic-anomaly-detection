"""Fixed frontend and central masked time-dilated CNN."""
import torch
from torch import nn
import torchaudio

def target_span(cfg):
    lo=(cfg["window_frames"]-cfg["target_frames"])//2
    return lo,lo+cfg["target_frames"]

def windows(n_frames,cfg):
    return range(0,n_frames-cfg["window_frames"]+1,cfg["stride_frames"])

def masked_context(x,cfg):
    lo,hi=target_span(cfg)
    mask=torch.zeros(x.shape[-1],device=x.device,dtype=torch.bool)
    mask[lo-cfg["guard_frames"]:hi+cfg["guard_frames"]]=True
    return x.masked_fill(mask,0)

def mel_for(cfg):
    transform=torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg["sample_rate"],n_fft=cfg["n_fft"],win_length=cfg["n_fft"],
        hop_length=cfg["hop"],n_mels=cfg["n_mels"],power=2.,center=False,
        norm=None,mel_scale="htk")
    def mel(x):
        return 10*transform(x).clamp_min(1e-10).log10()
    return mel

class MaskedCNN(nn.Module):
    def __init__(self,cfg,n_ids):
        super().__init__()
        self.cfg=cfg
        lo,hi=target_span(cfg)
        g=cfg["guard_frames"]
        if (g+1)*cfg["hop"]<cfg["n_fft"] or not (0<lo-g and hi+g<cfg["window_frames"]):
            raise ValueError("Mask guard must leave visible context and prevent overlapping FFT samples")
        self.span=(lo,hi)
        w=cfg["channels"]
        d=cfg["embedding_dims"]
        self.ids=nn.Embedding(n_ids,d)
        self.project=nn.Conv1d(cfg["n_mels"]+d+1,w,1)
        self.blocks=nn.ModuleList(nn.Sequential(nn.Conv1d(w,w,3,padding=step,dilation=step),
                                  nn.GELU(),nn.Conv1d(w,w,1)) for step in (1,2,4,8,16,32))
        self.head=nn.Conv1d(w,cfg["n_mels"],1)

    def forward(self,x,ids):
        if x.ndim!=3 or x.shape[1:]!=(self.cfg["n_mels"],self.cfg["window_frames"]):
            raise ValueError("Expected [batch, mel, window_frames]")
        lo,hi=self.span
        mask=torch.zeros_like(x[:,:1])
        guard=self.cfg["guard_frames"]
        mask[:,:,lo-guard:hi+guard]=1
        # Every residual connection begins downstream of explicit masking.
        visible=masked_context(x,self.cfg)
        cond=self.ids(ids).unsqueeze(-1).expand(-1,-1,x.shape[-1])
        h=self.project(torch.cat((visible,mask,cond),dim=1))
        for block in self.blocks:
            h=h+block(h)
        return self.head(h[...,lo:hi])
