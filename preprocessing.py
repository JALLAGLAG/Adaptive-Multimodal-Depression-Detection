"""Feature extraction helpers; authorized local inputs only. Achraf Jallaglag."""
import numpy as np
import torch
from scipy.stats import skew,kurtosis

def audio_features(path):
    import librosa
    y,sr=librosa.load(path,sr=16000); size=5*sr; stride=size//2
    y=np.pad(y,(0,max(0,size-len(y))))
    out=[]
    for start in range(0,len(y)-size+1,stride):
        z=y[start:start+size]; kw=dict(sr=sr,n_fft=400,hop_length=160,window='hamming')
        m=librosa.feature.mfcc(y=z,n_mfcc=13,**kw); mel=librosa.power_to_db(librosa.feature.melspectrogram(y=z,n_mels=40,**kw))
        out.append(np.concatenate([m,librosa.feature.delta(m),librosa.feature.delta(m,order=2),mel]).T)
    return np.asarray(out,dtype=np.float32)

def landmark_images(x):
    x=np.asarray(x,dtype=np.float32).reshape(-1,68,3)
    if not len(x): raise ValueError('Empty landmarks')
    x=(x-x.mean((0,1)))/(x.std((0,1))+1e-6)
    idx=np.linspace(0,len(x)-1,16).astype(int) if len(x)>=16 else np.arange(16)%len(x)
    return torch.nn.functional.interpolate(torch.tensor(x[idx])[:,None],size=(224,224),mode='bilinear',align_corners=False).repeat(1,3,1,1)

@torch.no_grad()
def visual_features(x):
    from torchvision.models import vgg16,VGG16_Weights
    model=vgg16(weights=VGG16_Weights.DEFAULT).features.eval()
    return model(landmark_images(x)).mean((2,3)).numpy()

def behavioral_features(x,mean,std):
    x=(np.asarray(x)-mean)/np.maximum(std,1e-6)
    return np.nan_to_num(np.concatenate([x.mean(0),x.std(0),skew(x,axis=0),kurtosis(x,axis=0),np.percentile(x,25,axis=0),np.percentile(x,75,axis=0)])).astype('float32')

@torch.no_grad()
def text_features(text):
    from transformers import AutoTokenizer,AutoModel
    tok=AutoTokenizer.from_pretrained('bert-base-uncased'); model=AutoModel.from_pretrained('bert-base-uncased').eval()
    ids=tok.encode(text,add_special_tokens=False); chunks=[ids[i:i+510] for i in range(0,len(ids),510)] or [[]]
    return torch.stack([model(torch.tensor([tok.build_inputs_with_special_tokens(c)])).last_hidden_state[:,0].squeeze(0) for c in chunks]).mean(0).numpy()
