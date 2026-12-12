"""Participant-level research training; Achraf Jallaglag."""
import argparse,random,json,copy
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import f1_score,roc_auc_score,accuracy_score,average_precision_score
from model import Model

def run(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    with np.load(args.input,allow_pickle=False) as f: d={k:f[k] for k in f.files}
    if len(set(d['participant_id'].tolist()))!=len(d['participant_id']): raise ValueError('One row per participant required')
    y=(d['phq8']>=10).astype('float32'); split=d['split']; tr=split=='train'; va=split=='val'; te=split=='test'
    if not all(m.any() for m in (tr,va,te)) or not np.all(tr|va|te): raise ValueError('Invalid split')
    keys=['audio','visual','behavioral','text']+(['visual2'] if 'visual2' in d else [])
    for k in keys:
        x=d[k].astype('float32'); axes=tuple(range(x.ndim-1)); mu=x[tr].mean(axes); sd=x[tr].std(axes); d[k]=(x-mu)/np.maximum(sd,1e-6)
    def loader(mask,shuffle=False): return DataLoader(TensorDataset(*[torch.tensor(d[k][mask]) for k in keys],torch.tensor(y[mask])),batch_size=args.batch,shuffle=shuffle)
    model=Model(d['visual'].shape[-1],args.mode,tuple(map(int,args.modalities.split(','))),d['visual2'].shape[-1] if 'visual2' in d else None)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr); pos=y[tr].sum()
    if pos==0 or pos==tr.sum(): raise ValueError('Training needs both classes')
    weight=torch.tensor((tr.sum()-pos)/pos,dtype=torch.float32)
    def predict(mask):
        model.eval(); p=[]; labels=[]
        with torch.no_grad():
            for *x,z in loader(mask): p.extend(model(*x).sigmoid().tolist()); labels.extend(z.tolist())
        return np.array(labels),np.array(p)
    best=-1; wait=0
    for epoch in range(args.epochs):
        model.train()
        for *x,z in loader(tr,True):
            logits=model(*x); bce=torch.nn.functional.binary_cross_entropy_with_logits(logits,z,reduction='none'); focal=((1-torch.exp(-bce))**2*bce).mean(); weighted=torch.nn.functional.binary_cross_entropy_with_logits(logits,z,pos_weight=weight)
            loss=(focal+weighted)/2; opt.zero_grad(); loss.backward(); opt.step()
        labels,p=predict(va); thresholds=np.arange(10,91)/100; scores=[f1_score(labels,p>=t,zero_division=0) for t in thresholds]; i=int(np.argmax(scores))
        if scores[i]>best: best=scores[i]; state=copy.deepcopy(model.state_dict()); threshold=float(thresholds[i]); wait=0
        else: wait+=1
        if wait>=args.patience: break
    model.load_state_dict(state); labels,p=predict(te); pred=p>=threshold
    return dict(seed=args.seed,threshold=threshold,f1=f1_score(labels,pred,zero_division=0),accuracy=accuracy_score(labels,pred),auc=roc_auc_score(labels,p) if len(set(labels))==2 else None,ap=average_precision_score(labels,p))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('input'); p.add_argument('--mode',choices=['attention','early','late'],default='attention'); p.add_argument('--modalities',default='0,1,2,3'); p.add_argument('--seed',type=int,default=42); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch',type=int,default=16); p.add_argument('--lr',type=float,default=.001); p.add_argument('--patience',type=int,default=10); print(json.dumps(run(p.parse_args()),indent=2))
