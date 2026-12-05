"""Search sprite position, size and orientation before refining a pixel-likelihood fit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from train import ROOT, SEED,log
from train_cnn import load_pixels,image_examples
from matchups import split_rows
from registration import observe,unit


def create_poses():
    out=[]
    # Coarse search includes locations outside the central region. The
    # foreground centroid in a cropped image is biased toward the visible part.
    for flip in [False,True]:
        for angle in np.arange(-84,85,21):
            for r in (4.8,6.5,8.6,11.3,14.5):
                for cy in [4.,9.5,15.,20.5,26.]:
                    for cx in [4.,9.5,15.,20.5,26.]:
                        m=cv2.getRotationMatrix2D((23.5,23.5),angle,r/10)
                        if flip:
                            m[0]*=-1
                            m[0,2]+=47.
                        m[:,2]+=[cx-23.5,cy-23.5]
                        out.append(m)
    return np.array(out,dtype='f')


def make_dictionary(template,poses):
    # Each of the 25 translations is a crop of the same rotated/scaled raster.
    # Sample crops on a common higher-resolution canvas.
    dictionary=np.empty((len(poses),12,12),np.uint8)
    for start in range(0,len(poses),25):
        m=poses[start].copy()
        m[:,2]+=28
        canvas=cv2.warpAffine(template,m,(80,80),flags=cv2.INTER_LINEAR)
        for offset in range(25):
            cy,cx=divmod(offset,5)
            patch=cv2.getRectSubPix(canvas,(32,32),(43.5-cx*5.5,43.5-cy*5.5))
            dictionary[start+offset]=cv2.resize(patch,(12,12),interpolation=cv2.INTER_AREA)
    return unit(dictionary)


def compare(target,smooth,master,initial):
    transform=cv2.invertAffineTransform(initial)
    try:
        cc,m=cv2.findTransformECC(smooth,master,transform.copy(),cv2.MOTION_AFFINE,
                                  (3,25,.00006),None,3)
        lin=m[:,:2]
        det=lin[0,0]*lin[1,1]-lin[0,1]*lin[1,0]
        # Disallow extreme warps which can fit a wrong silhouette to a crop.
        if not np.isfinite(cc) or abs(det)<.2 or abs(det)>8 or (lin*lin).sum()/abs(det)>3.5:
            m=transform
    except cv2.error:
        m=transform
    proj=cv2.warpAffine(master,m,(32,32),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    best=-10.
    for sigma in (.35,.9,1.55,2.3):
        signal=cv2.GaussianBlur(proj,(0,0),sigma)
        cc=cv2.matchTemplate(target,signal,cv2.TM_CCOEFF_NORMED)[0,0]
        best=max(best,cc)
    return best


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true');parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--k',type=int,default=12);parser.add_argument('--oracle',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    px,p,ids,y,test,_=load_pixels();tr,va=split_rows(p)
    suffix='full' if args.full else 'val'
    pred=np.load(ROOT/'data'/f"shape-pred-{'test' if args.full else 'val'}.npz")
    selected=pred['images'];labels=pred['indices'][:,:args.k]
    if args.limit:
        vi,vl=image_examples(p[va],ids[va])
        choice=np.random.default_rng(SEED).permutation(len(vi))[:args.limit]
        ix=np.searchsorted(selected,vi[choice]); selected,labels=selected[ix],labels[ix]
        truth=vl[choice]-1
        if args.oracle: labels=np.column_stack((labels,truth))
    bank=np.load(ROOT/'data'/f'masters-{suffix}.npy')
    poses=create_poses()
    data=[observe(raw)[0].astype('f') for raw in px[selected,0]]
    smooth=[cv2.GaussianBlur(x,(3,3),.82) for x in data]
    small=unit(np.stack([cv2.resize(s,(12,12),interpolation=cv2.INTER_AREA) for s in smooth]))
    score=np.full(labels.shape,-1,'f')
    # Reuse each class dictionary across all queries considering that identity.
    def process(c):
        rows,columns=np.where(labels==c)
        if not len(rows): return
        dic=make_dictionary(bank[c],poses)
        master=bank[c].astype('f')/255
        for start in range(0,len(rows),160):
            sel=rows[start:start+160]
            v=small[sel]@dic.T
            half=v.shape[1]//2
            best=np.stack((v[:,:half].argmax(1),half+v[:,half:].argmax(1)),1)
            for j,row in enumerate(sel):
                values=[compare(data[row],smooth[row],master,poses[pos]) for pos in best[j]]
                score[row,columns[start+j]]=max(values)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c,_ in enumerate(pool.map(process,range(len(bank)))):
            if c and c%250==0: log(f"Compared {c}/1025 template classes")
    if args.limit:
        log(f"Recognition {(labels[np.arange(len(labels)),score.argmax(1)]==truth).mean():.3%}; candidate recall {(labels==truth[:,None]).any(1).mean():.3%}")
    name=f"likelihood-{suffix}"+(f"-probe{args.limit}" if args.limit else '')
    np.savez(ROOT/'data'/f'{name}.npz',images=selected,indices=labels,values=score)


if __name__=='__main__': main()
