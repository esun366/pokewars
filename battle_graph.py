"""Share matchup evidence between Pokémon with similar measured opponent profiles."""
import argparse
import numpy as np
import torch
from train import ROOT,SEED,log
from train_cnn import load_pixels
from matchups import split_rows


def neighbors(initial):
    z=np.log(np.clip(initial/10,1e-5,1-1e-5)/np.clip(1-initial/10,1e-5,1))
    z=z-z.mean(0)[None,:]-z.mean(1)[:,None]+z.mean()
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1)
    distance=np.maximum(0,1-z@z.T); np.fill_diagonal(distance,10)
    inds=np.argsort(distance,axis=1)[:,:12]
    dist=np.take_along_axis(distance,inds,axis=1)
    w=np.exp(-dist/.055)
    w=w/np.maximum(w.sum(1,keepdims=True),.75)
    return torch.from_numpy(inds),torch.from_numpy(w)


def fit(ids,y,rank,lam,initial,val):
    torch.manual_seed(SEED)
    n=1025; i,j=(ids-1).T
    tar=torch.zeros(n,n); w=torch.zeros(n,n)
    tar[i,j]=torch.from_numpy(y.astype('f')/10);tar[j,i]=1-tar[i,j];w[i,j]=w[j,i]=1;w/=w.sum()
    angle=torch.asin(2*tar.clamp(.00015,.99985)-1)
    group,gw=neighbors(initial)
    u=torch.nn.Parameter(torch.randn(n,rank)*.2); v=torch.nn.Parameter(torch.randn(n,rank)*.2)
    rating=torch.nn.Parameter(torch.zeros(n,1))
    opt=torch.optim.Adam([u,v,rating],lr=.052)
    best=10
    for step in range(500):
        inter=u@v.T
        logits=inter-inter.T+rating-rating.T
        prob=logits.sigmoid()
        smooth=((gw[:,:,None]*((u[:,None]-u[group]).square()+(v[:,None]-v[group]).square())).sum(1)).mean()
        loss=(((2*torch.atan(torch.tanh(logits/4))-angle).square()+.8*(prob-tar).square())*w).sum()
        loss=loss+lam*smooth+.0015*(u.square().mean()+v.square().mean())
        opt.zero_grad();loss.backward();opt.step()
        if step in [299,399]: opt.param_groups[0]['lr']*=.45
        if (step+1)%100==0:
            mat=prob.detach().numpy()*10
            if val is None:
                out=mat.copy()
            else:
                i,j,yt=val; e=np.mean((mat[i,j]-yt)**2)**.5
                if e<best: best=e;out=mat.copy()
    return out,best


if __name__=='__main__':
    ps=argparse.ArgumentParser()
    ps.add_argument('--full',action='store_true');ps.add_argument('--ranks',nargs='+',type=int,default=[14,24])
    ps.add_argument('--pseudo',action='store_true')
    ps.add_argument('--penalties',nargs='+',type=float,default=[.025,.12,.5])
    args=ps.parse_args();torch.set_num_threads(4)
    _,p,ids,y,_,_=load_pixels();train,v=split_rows(p); known=ids[:,0]>0
    use=known if args.full else known&train; v=v[known[v]]; val=None if args.full else (*((ids[v]-1).T),y[v])
    su='full' if args.full else 'val'; ini=np.load(ROOT/'data'/f'battle-{su}-12.npy')
    train_ids,train_y=ids[use],y[use]
    if args.pseudo:
        pseudo=np.load(ROOT/'data'/f'pseudo-{su}.npz')
        train_ids=np.concatenate((train_ids,pseudo['pairs']))
        train_y=np.concatenate((train_y,y[pseudo['rows']]))
    for rank in args.ranks:
        for lam in args.penalties:
            mat,e=fit(train_ids,train_y,rank,lam,ini,val)
            label='augmented' if args.pseudo else 'graph'
            np.save(ROOT/'data'/f'battle-{label}-{su}-{rank}-{lam}.npy',mat)
            if val is None: log(f'Saved full-data rank {rank} penalty {lam} matrix')
            else: log(f'rank {rank} penalty {lam} known-ID RMSE {e:.5f}')
