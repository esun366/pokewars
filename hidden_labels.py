"""Infer missing training identities from image evidence and observed training battles."""
import argparse
import numpy as np
from scipy.special import logsumexp
from train import ROOT,log
from train_cnn import load_pixels
from matchups import split_rows


def infer(images,choices,logits,pairs,target,table,seen):
    index=np.searchsorted(images,pairs)
    left,right=index.T
    prior=(logits[:,:20].astype('f')-logits[:,:1])/1.1
    choices=choices[:,:20]
    k=choices.shape[1]
    factors=np.empty((len(pairs),k,k),'f')
    angular=lambda x:np.arcsin(np.clip(2*x/10-1,-.9999,.9999))
    angle=angular(target)
    for start in range(0,len(left),1000):
        take=slice(start,start+1000)
        a,b=choices[left[take],:,None],choices[right[take],None,:]
        delta=angular(table[a,b])-angle[take,None,None]
        f=-1.65*np.log1p((delta/.094)**2)
        factors[take]=np.where((a<b)&~seen[a,b],f,-15)
    ml=np.zeros((len(pairs),k),'f'); mr=ml.copy();post=prior.copy()
    for step in range(6):
        nl=np.empty_like(ml);nr=np.empty_like(mr)
        for start in range(0,len(left),800):
            take=slice(start,start+800)
            a=post[left[take]]-ml[take];b=post[right[take]]-mr[take]
            nl[take]=logsumexp(factors[take]+b[:,None,:],axis=2)
            nr[take]=logsumexp(factors[take]+a[:,:,None],axis=1)
        ml=.25*ml+.75*np.maximum(nl-nl.max(1,keepdims=True),-9)
        mr=.25*mr+.75*np.maximum(nr-nr.max(1,keepdims=True),-9)
        post=prior.copy()
        np.add.at(post,left,ml);np.add.at(post,right,mr)
    prob=np.exp(post-logsumexp(post,axis=1,keepdims=True))
    idx=post.argmax(1); ident=choices[np.arange(len(idx)),idx]
    conf=prob.max(1)
    return ident,conf


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    _,p,ids,y,_,_=load_pixels();tr,v=split_rows(p);tr=np.ones(len(p),bool) if args.full else tr
    suffix='full' if args.full else 'val'
    matrix=np.load(ROOT/'data'/f'battle-graph-{suffix}-24-0.12.npy')
    z=np.load(ROOT/'data'/'views-unknown.npz')
    known=tr&(ids[:,0]>0); use=tr&~(ids[:,0]>0)
    seen=np.zeros((1025,1025),bool);seen[tuple((ids[known]-1).T)]=True
    im=z['images']; label,conf=infer(im,z['indices'],z['values'],p[use],y[use],matrix,seen)
    present=np.isin(im,np.unique(p[use]))
    confident=present&(conf>.985)
    log(f"High-confidence inferred identities for {sum(confident):,} of {sum(present):,} unlabeled training images")
    both=np.all(conf[np.searchsorted(im,p[use])]>.985,axis=1)
    pi=label[np.searchsorted(im,p[use][both])]; rowids=np.where(use)[0][both]
    ok=(pi[:,0]<pi[:,1])&~seen[pi[:,0],pi[:,1]]
    key=pi[:,0].astype('int64')*1025+pi[:,1]
    _,rev,cnt=np.unique(key,return_inverse=True,return_counts=True)
    ok &=cnt[rev]==1
    log(f"Recovered {sum(ok):,} additional distinct training matchups")
    np.savez(ROOT/'data'/f'pseudo-{suffix}.npz',images=im[confident],labels=label[confident],
             confidence=conf[confident],rows=rowids[ok],pairs=pi[ok]+1)
