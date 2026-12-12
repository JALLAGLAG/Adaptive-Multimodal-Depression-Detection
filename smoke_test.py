import torch
from model import Model
if __name__=='__main__':
    torch.set_num_threads(1)
    a=torch.randn(2,2,5,79); v=torch.randn(2,4,512); b=torch.randn(2,198); t=torch.randn(2,768)
    for mode in ('attention','early','late'):
        m=Model(mode=mode); z=m(a,v,b,t); assert z.shape==(2,); z.sum().backward()
    assert Model(512,dual_dim=1024)(a,v,b,t,torch.randn(2,4,1024)).shape==(2,)
    print('Synthetic forward/backward tests passed.')
