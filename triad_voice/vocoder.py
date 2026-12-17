"""Native neural waveform generator for TRIAD linear spectral features."""
import torch
from torch import nn
import torch.nn.functional as F

class Residual(nn.Module):
    def __init__(self,c,d):
        super().__init__()
        self.net=nn.Sequential(nn.LeakyReLU(0.1),nn.Conv1d(c,c,3,padding=d,dilation=d),
                               nn.LeakyReLU(0.1),nn.Conv1d(c,c,3,padding=1))
    def forward(self,x):
        return x+self.net(x)

class NeuralVocoder(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        import math
        if math.prod(cfg["upsample"])!=cfg["hop"]:
            raise ValueError("Upsampling product must equal hop size")
        c=cfg["channels"]
        self.pre=nn.Conv1d(cfg["n_fft"]//2+1,c,7,padding=3)
        self.blocks=nn.ModuleList()
        for factor in cfg["upsample"]:
            nxt=max(16,c//2)
            # Even factors give exactly factor times input length.
            if factor%2: raise ValueError("Use even upsampling factors")
            self.blocks.append(nn.Sequential(nn.LeakyReLU(0.1),
                nn.ConvTranspose1d(c,nxt,2*factor,stride=factor,padding=factor//2),
                Residual(nxt,1),Residual(nxt,3),Residual(nxt,9)))
            c=nxt
        self.out=nn.Conv1d(c,1,7,padding=3)
    def forward(self,spec):
        # [B,T,F] -> [B,1,T*hop]
        x=self.pre(spec.transpose(1,2))
        for block in self.blocks: x=block(x)
        return torch.tanh(self.out(F.leaky_relu(x,0.1)))

class WaveDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        sizes=[1,16,32,64,128,128]
        self.layers=nn.ModuleList([nn.Conv1d(a,b,15 if i==0 else 9,
            stride=1 if i==0 else 4,padding=7 if i==0 else 4)
            for i,(a,b) in enumerate(zip(sizes,sizes[1:]))])
        self.out=nn.Conv1d(sizes[-1],1,3,padding=1)
    def forward(self,x):
        features=[]
        for layer in self.layers:
            x=F.leaky_relu(layer(x),0.1)
            features.append(x)
        return self.out(x),features

class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.nets=nn.ModuleList([WaveDiscriminator() for _ in range(2)])
    def forward(self,x):
        results=[]
        for i,net in enumerate(self.nets):
            if i: x=F.avg_pool1d(x,4,stride=2,padding=1)
            results.append(net(x))
        return results

def spectral_loss(fake,real):
    fake,real=fake.squeeze(1).float(),real.squeeze(1).float()
    loss=0.0
    for n,h in ((256,64),(512,128),(1024,256)):
        if fake.shape[-1]<=n//2: continue
        win=torch.hann_window(n,device=fake.device)
        a=torch.stft(fake,n_fft=n,hop_length=h,window=win,return_complex=True).abs()
        b=torch.stft(real,n_fft=n,hop_length=h,window=win,return_complex=True).abs()
        loss=loss+(a.log1p()-b.log1p()).abs().mean() + (a-b).norm()/(b.norm()+1e-6)
    return loss/3
