"""Combine shape predictions under small label-preserving changes of viewpoint."""
import argparse
import numpy as np
import torch
from torch.nn import functional as F
from train import ROOT,log
from train_cnn import load_pixels
from vision import ShapeNet
from matchups import split_rows


@torch.inference_mode()
def run(net,px,images,device):
    vv=[]; ii=[]
    for start in range(0,len(images),384):
        raw=torch.from_numpy(px[images[start:start+384]]).float().to(device)
        logits=net(raw)+net(raw.flip((3,)))
        background=raw.amax((2,3),keepdim=True)*.87
        for deg,scale in [(-13.,1.06),(13.,1.06)]:
            a=np.deg2rad(deg); c=np.cos(a)*scale;s=np.sin(a)*scale
            m=torch.tensor([[c,-s,0],[s,c,0]],dtype=torch.float32,device=device)
            grid=F.affine_grid(m.expand(len(raw),2,3),raw.shape,align_corners=False)
            x=F.grid_sample(raw-background,grid,align_corners=False)+background
            logits+=.55*(net(x)+net(x.flip((3,))))
        vals,idx=(logits/4.2).topk(48,dim=1)
        vv.append(vals.cpu().numpy().astype('float16'));ii.append(idx.cpu().numpy().astype('int16'))
    return np.concatenate(vv),np.concatenate(ii)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sets',nargs='+',default=['val','unknown','test'])
    parser.add_argument('--checkpoint',default='shape-val.pt')
    parser.add_argument('--prefix',default='views')
    args=parser.parse_args()
    px,p,ids,y,test,_=load_pixels()
    tr,val=split_rows(p);device='mps';net=ShapeNet().to(device,memory_format=torch.channels_last)
    net.load_state_dict(torch.load(ROOT/args.checkpoint,map_location='cpu',weights_only=True)['net']);net.eval()
    sets={'val':p[val],'unknown':p[ids[:,0]<0],'test':test}
    for name in args.sets:
        images=np.unique(sets[name]);log(f'Predicting {len(images):,} {name} images')
        values,indices=run(net,px,images,device)
        np.savez(ROOT/'data'/f'{args.prefix}-{name}.npz',images=images,values=values,indices=indices)
        log(f'Wrote {name} probabilities')
