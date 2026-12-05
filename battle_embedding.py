"""Fit shared nonlinear battle interactions to matchup scores."""
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from matchups import split_rows
from train_cnn import load_pixels
from train import ROOT, SEED, log


class BattleNet(nn.Module):
    def __init__(self,initial,width):
        super().__init__()
        self.embedding=nn.Embedding.from_pretrained(initial,freeze=False)
        d=initial.shape[1]
        self.strength=nn.Embedding(1025,1)
        nn.init.zeros_(self.strength.weight)
        self.offense=nn.Linear(d,16,bias=False)
        self.defense=nn.Linear(d,16,bias=False)
        self.interaction=nn.Sequential(nn.Linear(d*3,width),nn.SiLU(),nn.Linear(width,width),
                                       nn.SiLU(),nn.Linear(width,1))

    def forward(self,i,j):
        a,b=self.embedding(i),self.embedding(j)
        ab=self.interaction(torch.cat([a,b,a*b],dim=-1)).squeeze(-1)
        ba=self.interaction(torch.cat([b,a,a*b],dim=-1)).squeeze(-1)
        return (ab-ba+(self.offense(a)*self.defense(b)-self.offense(b)*self.defense(a)).sum(-1)
                +(self.strength(i)-self.strength(j)).squeeze(-1))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--dims',type=int,default=24)
    parser.add_argument('--width',type=int,default=80)
    args=parser.parse_args()
    torch.set_num_threads(4); torch.manual_seed(SEED)
    _,p,ids,y,_,_=load_pixels()
    train,valid=split_rows(p)
    known=ids[:,0]>0
    train=known if args.full else known&train
    vr=valid[known[valid]]
    suffix='full' if args.full else 'val'
    a=np.load(ROOT/'data'/f'battle-{suffix}-12.npy')
    u,s,_=np.linalg.svd(a-5,full_matrices=False)
    initial=torch.from_numpy((u[:,:args.dims]*np.sqrt(s[:args.dims])).astype('f'))
    initial/=initial.std(0).clamp(min=.01)
    net=BattleNet(initial*.3,args.width)
    optimizer=torch.optim.AdamW([{'params':[net.embedding.weight,net.strength.weight],'lr':.009},
                                 {'params':list(net.offense.parameters())+list(net.defense.parameters())
                                           +list(net.interaction.parameters()),'lr':.002}],weight_decay=.02)
    pi=torch.from_numpy(ids[train]-1); target=torch.from_numpy((y[train]/10).astype('f'))
    angle=torch.asin(2*target.clamp(.00015,.99985)-1)
    vi=torch.from_numpy(ids[vr]-1)
    best=10
    for epoch in range(args.epochs):
        order=torch.randperm(len(pi))
        net.train()
        for indices in order.split(4096):
            i,j=pi[indices].T
            logits=net(i,j)
            loss=(2*torch.atan(torch.tanh(logits/4))-angle[indices]).square().mean()
            loss+=F.mse_loss(torch.sigmoid(logits),target[indices])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        if epoch+1 in (args.epochs//2,args.epochs*4//5):
            for group in optimizer.param_groups: group['lr']*=.35
        if (epoch+1)%5==0:
            net.eval()
            with torch.no_grad():
                preds=10*torch.sigmoid(net(*vi.T))
                error=np.mean((preds.numpy()-y[vr])**2)**.5
                log(f"epoch {epoch+1} known-ID {'training subset' if args.full else 'validation'} RMSE {error:.5f}")
                if error<best or args.full:
                    best=error
                    values=[]
                    for start in range(0,1025,12):
                        i=torch.arange(start,min(start+12,1025)).repeat_interleave(1025)
                        j=torch.arange(1025).repeat(len(i)//1025)
                        values.append(10*torch.sigmoid(net(i,j)).reshape(-1,1025))
                    np.save(ROOT/'data'/f'battle-neural-{suffix}.npy',torch.cat(values).numpy())


if __name__=='__main__': main()
