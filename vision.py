"""Learn Pokémon identities from noisy images and synthetic views of labeled shapes."""
import argparse
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from train import ROOT, SEED, log
from train_cnn import load_pixels, image_examples
from matchups import split_rows
from silhouettes import build_bank


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.main=nn.Sequential(nn.Conv2d(cin,cout,3,stride,1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(),
                                nn.Conv2d(cout,cout,3,1,1,bias=False),nn.BatchNorm2d(cout))
        self.skip=nn.Identity() if cin==cout else nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout))

    def forward(self,x):
        return F.relu(self.main(x)+self.skip(x))


class ShapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(1,40,3,1,1,bias=False),nn.BatchNorm2d(40),nn.ReLU(),
            nn.MaxPool2d(2),Block(40,48),Block(48,48),
            Block(48,96,2),Block(96,96),Block(96,160,2),Block(160,160),
            nn.AvgPool2d(2),nn.Flatten(),nn.Linear(640,384,bias=False),nn.BatchNorm1d(384),nn.ReLU(),
            nn.Linear(384,1025))

    def forward(self,x):
        x=x.float()
        x=x.mean((2,3),keepdim=True)-x
        x=x*torch.rsqrt(x.square().mean((2,3),keepdim=True)+32.)
        return self.features(x.contiguous(memory_format=torch.channels_last))


def warp(images, angle, sx, sy, tx, ty, flip):
    cos,sin=angle.cos(),angle.sin()
    matrix=torch.stack([cos*sx*flip,-sin*sy,tx,sin*sx*flip,cos*sy,ty],dim=1).reshape(-1,2,3)
    grid=F.affine_grid(matrix,(len(images),1,32,32),align_corners=False)
    return F.grid_sample(images,grid,padding_mode='border',align_corners=False)


def render(bank,labels,device):
    n=len(labels)
    r=torch.rand(n,16,device=device)
    source=bank[labels,(r[:,0]*bank.shape[1]).long()].float()[:,None]/255
    scale=.82+r[:,1]*.67
    angle=(r[:,2]-.5)*1.20
    x=warp(source,angle,scale*(.90+.20*r[:,3]),scale,(r[:,4]-.5)*.45,(r[:,5]-.5)*.45,
           torch.sign(r[:,6]-.5))
    def expand(column):
        return r[:,column,None,None,None]
    # Blur and impulse/Gaussian noise vary independently across examples.
    blur=expand(7)**1.75
    x=(1-blur)*x+blur*F.avg_pool2d(x,5,1,2,count_include_pad=False)
    x=(.70+.21*expand(8))-(.21+.58*expand(9))*x
    x += torch.randn_like(x)*(.024+.15*expand(10))
    coin=torch.rand_like(x)
    rate=.030*expand(11)
    x=torch.where(coin<rate,torch.zeros_like(x),torch.where(coin>1-rate,torch.ones_like(x),x))
    return (255*x.clamp(0,1))


@torch.no_grad()
def predict_top(net,pixels,images,device,batch=384,k=16,flip=True):
    net.eval()
    values,indices=[],[]
    for start in range(0,len(images),batch):
        x=pixels[images[start:start+batch]].to(device)
        out=net(x)
        if flip:
            out=(out+net(x.flip(dims=(3,))))*.5
        v,i=out.topk(k,dim=1)
        values.append(v.cpu().numpy())
        indices.append(i.cpu().numpy().astype(np.int16))
    return np.concatenate(values),np.concatenate(indices)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=45)
    parser.add_argument('--batch',type=int,default=384)
    parser.add_argument('--device',default='mps')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--predict',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    device=torch.device(args.device)
    px,p,ids,y,test,_=load_pixels()
    fit,val=split_rows(p)
    suffix='full' if args.full else 'val'
    checkpoint=ROOT/f"shape-{suffix}.pt"
    images,labels=image_examples(p if args.full else p[fit],ids if args.full else ids[fit])
    labels-=1
    vi,vl=image_examples(p[val],ids[val])
    vl-=1
    probe=rng.choice(len(vi),4096,replace=False)
    bankfile=ROOT/'data'/f"silhouettes-{suffix}.npy"
    if not bankfile.exists():
        log("Extracting clean silhouette examples")
        np.save(bankfile,build_bank(px,images,labels))
    bank=torch.from_numpy(np.load(bankfile)).to(device)
    pixels=torch.from_numpy(px)
    net=ShapeNet().to(device,memory_format=torch.channels_last)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
    start_epoch=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        net.load_state_dict(saved['net'])
        optimizer.load_state_dict(saved['optimizer'])
        start_epoch=saved['epoch']
    for epoch in range(start_epoch,args.epochs):
        net.train()
        t=time.monotonic()
        lr=.00014+.0019*(1+math.cos(math.pi*epoch/args.epochs))/2
        for group in optimizer.param_groups:
            group['lr']=lr
        permutation=rng.permutation(len(images))
        for start in range(0,len(images),args.batch):
            rows=permutation[start:start+args.batch]
            if len(rows)<2: continue
            yb=torch.from_numpy(labels[rows]).to(device)
            real_count=max(1,round(len(rows)*.53))
            raw=pixels[images[rows[:real_count]]].to(device).float()
            r=torch.rand(real_count,6,device=device)
            scale=.91+.19*r[:,0]
            raw=warp(raw,(r[:,1]-.5)*.38,scale,scale,(r[:,2]-.5)*.15,(r[:,3]-.5)*.15,torch.sign(r[:,4]-.5))
            x=torch.cat((raw,render(bank,yb[real_count:],device)))
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(x),yb)
            loss.backward()
            optimizer.step()
        score,idx=predict_top(net,pixels,vi[probe],device,flip=False)
        acc=(idx[:,0]==vl[probe]).mean()
        top=(idx==vl[probe,None]).any(1).mean()
        log(f"epoch {epoch+1}/{args.epochs} probe top1 {acc:.3%} top16 {top:.3%} time {time.monotonic()-t:.1f}s")
        if (epoch+1)%3==0 or epoch+1==args.epochs:
            tmp=checkpoint.with_suffix('.partial.pt')
            torch.save(dict(epoch=epoch+1,net=net.state_dict(),optimizer=optimizer.state_dict()),tmp)
            tmp.replace(checkpoint)
    if args.predict:
        for name,pairs in [('test',test)] if args.full else [('val',p[val])]:
            selected=np.unique(pairs)
            v,i=predict_top(net,pixels,selected,device)
            np.savez(ROOT/'data'/f'shape-pred-{name}.npz',images=selected,values=v,indices=i)
            log(f"Saved {name} predictions")


if __name__=='__main__':
    main()
