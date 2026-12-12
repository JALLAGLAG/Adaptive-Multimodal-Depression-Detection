"""Research prototype. Repository author: Achraf Jallaglag."""
import torch
from torch import nn

class Encoder(nn.Module):
    def __init__(self, dim, out):
        super().__init__(); self.rnn=nn.LSTM(dim,out//2,batch_first=True,bidirectional=True)
    def forward(self,x):
        _,(h,_)=self.rnn(x); return torch.cat([h[-2],h[-1]],-1)

class DualBackbone(nn.Module):
    def __init__(self,a,b):
        super().__init__(); self.a=nn.Linear(a,256); self.b=nn.Linear(b,256); self.score=nn.Linear(256,1); self.encoder=Encoder(256,512)
    def forward(self,a,b):
        x=torch.stack([self.a(a),self.b(b)],2); return self.encoder((x*self.score(x).softmax(2)).sum(2))

class Model(nn.Module):
    def __init__(self,visual_dim=512,mode='attention',modalities=(0,1,2,3),dual_dim=None):
        super().__init__(); self.mode=mode; self.modalities=modalities
        self.audio=Encoder(79,256); self.visual=Encoder(visual_dim,512) if dual_dim is None else DualBackbone(visual_dim,dual_dim)
        self.proj=nn.ModuleList(nn.Linear(d,256) for d in (256,512,198,768)); self.score=nn.Sequential(nn.Linear(256,256),nn.Tanh(),nn.Linear(256,1))
        self.head=nn.Sequential(nn.Linear(256*len(modalities) if mode=='early' else 256,128),nn.ReLU(),nn.Dropout(.5),nn.Linear(128,1))
        self.late=nn.ModuleList(nn.Linear(256,1) for _ in modalities)
    def forward(self,a,v,b,t,v2=None):
        n,s,f,d=a.shape; a=self.audio(a.reshape(n*s,f,d)).reshape(n,s,256).mean(1)
        v=self.visual(v) if v2 is None else self.visual(v,v2)
        x=torch.stack([self.proj[i](z) for i,z in enumerate((a,v,b,t)) if i in self.modalities],1)
        if self.mode=='early': return self.head(x.flatten(1)).squeeze(-1)
        if self.mode=='late':
            p=torch.stack([h(x[:,i]).sigmoid() for i,h in enumerate(self.late)]).mean(0); return torch.logit(p.clamp(1e-6,1-1e-6)).squeeze(-1)
        return self.head((x*self.score(x).softmax(1)).sum(1)).squeeze(-1)
