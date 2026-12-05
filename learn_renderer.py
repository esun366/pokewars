"""Estimate each sprite and nuisance parameters from many independent labeled images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from train import ROOT,log
from train_cnn import load_pixels,image_examples
from matchups import split_rows
from registration import observe,unit
from likelihood import create_poses,make_dictionary


def fit_pose(target,smooth,master,initial):
    m0=cv2.invertAffineTransform(initial)
    try:
        cc,m=cv2.findTransformECC(smooth,master,m0.copy(),cv2.MOTION_AFFINE,(3,27,.00004),None,3)
        det=np.linalg.det(m[:,:2])
        if not np.isfinite(cc) or abs(det)<.20 or abs(det)>8 or (m[:,:2]**2).sum()/abs(det)>4:
            m=m0
    except cv2.error:
        m=m0
    shape=cv2.warpAffine(master,m,(32,32),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    best=None
    for sigma in (.42,.95,1.60,2.32):
        blurred=cv2.GaussianBlur(shape,(0,0),sigma)
        cc=cv2.matchTemplate(target,blurred,cv2.TM_CCOEFF_NORMED)[0,0]
        if best is None or cc>best[0]: best=cc,sigma,blurred
    return best[0],m,best[1],best[2]


def templates_for_class(raw,base,poses):
    master=base.astype('f')/255
    data=[observe(x)[0] for x in raw]
    smooth=[cv2.GaussianBlur(x,(3,3),.8) for x in data]
    small=unit(np.stack([cv2.resize(x,(12,12),interpolation=cv2.INTER_AREA) for x in smooth]))
    dictionary=make_dictionary(base,poses)
    corr=small@dictionary.T;half=corr.shape[1]//2
    k=np.stack([corr[:,:half].argmax(1),half+corr[:,half:].argmax(1)],1)
    matrix=[];stats=[]; warps=[]; weights=[]
    for i in range(len(data)):
        alternatives=[fit_pose(data[i],smooth[i],master,poses[j]) for j in k[i]]
        cc,m,sigma,blurred=max(alternatives,key=lambda x:x[0])
        rawf=raw[i].astype('f')
        valid=(rawf!=25)&(rawf!=245)&(rawf!=255)&(rawf!=0)
        xx=blurred[valid]; yy=rawf[valid]
        coef=np.cov(xx,yy,ddof=0)[0,1]/max(xx.var(),1e-4)
        bg=yy.mean()-coef*xx.mean()
        fg=(rawf-bg)/min(-10.,coef)
        res=rawf-(bg+coef*blurred)
        noise=max(5,np.median(np.abs(res[valid]))*1.4826)
        weight=valid*np.clip(2.4*noise/(np.abs(res)+1),0,1)
        weight=weight.astype('f')*max(.01,cc)**4/((sigma+.4)**1.8*(.1+(noise/max(20,-coef))**2))
        warp=lambda x:cv2.warpAffine(x,m,(48,48),flags=cv2.INTER_LINEAR)
        warps.append(warp((np.clip(fg,-.35,1.35)*weight).astype('f')))
        weights.append(warp(weight))
        matrix.append(m)
        stats.append([cc,sigma,bg,-coef,noise])
    avg=np.sum(warps,0)/np.maximum(.001,np.sum(weights,0))
    # Mild unsharp masking compensates for interpolating the small observations.
    fine=avg+1.15*(avg-cv2.GaussianBlur(avg,(0,0),1.05))
    template=np.clip(.9*fine+.1*master,0,1)
    return np.uint8(255*template),np.stack(matrix),np.float32(stats)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--full',action='store_true')
    ar=args.parse_args();suffix='full' if ar.full else 'val'
    cv2.setNumThreads(1)
    px,p,ids,y,t,_=load_pixels();tr,v=split_rows(p)
    imgs,labels=image_examples(p if ar.full else p[tr],ids if ar.full else ids[tr]);labels-=1
    bases=np.load(ROOT/'data'/f'masters-{suffix}.npy'); poses=create_poses()
    stats=np.empty((len(imgs),5),'f');mats=np.empty((len(imgs),2,3),'f');learned=np.empty_like(bases)
    def work(c):
        rows=np.where(labels==c)[0]; temp,ms,ss=templates_for_class(px[imgs[rows],0],bases[c],poses)
        learned[c]=temp;mats[rows]=ms;stats[rows]=ss
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c,_ in enumerate(pool.map(work,range(len(bases)))):
            if c and c%250==0:log(f'Recovered rendering parameters for {c} classes')
    np.savez(ROOT/'data'/f'renderer-{suffix}.npz',masters=learned,images=imgs,labels=labels,
             matrices=mats,stats=stats)
