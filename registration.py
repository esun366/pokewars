"""Recognize noisy silhouettes by retrieving and registering learned shape templates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from train import ROOT, SEED, log
from train_cnn import load_pixels, image_examples
from matchups import split_rows

ANGLES=np.arange(-90,91,10)


def observe(raw):
    x=raw.astype(np.float32)
    med=cv2.medianBlur(raw,3).astype(np.float32)
    # Suppress salt-and-pepper outliers while preserving coherent fine edges.
    deviation=np.abs(x-med)
    noise=np.median(deviation)
    x=np.where(deviation>max(42,noise*4.3),med,x)
    sm=cv2.GaussianBlur(x,(3,3),.8)
    lo,hi=np.percentile(sm,[7,82])
    for _ in range(3):
        mask=sm<(lo+hi)/2
        if mask.all() or not mask.any(): break
        lo,hi=sm[mask].mean(),sm[~mask].mean()
    contrast=max(hi-lo,10)
    shape=(hi-sm)/contrast
    soft=np.clip((shape-.18)/.72,0,1)
    m=cv2.moments(soft)
    total=max(m['m00'],.001)
    cx,cy=m['m10']/total,m['m01']/total
    radius=max(2.,np.sqrt((m['mu20']+m['mu02'])/total))
    return (hi-x)/contrast,soft,(cx,cy,radius)


def affine(cx,cy,scale,angle=0,flip=False,center=23.5):
    m=cv2.getRotationMatrix2D((cx,cy),angle,scale)
    m[:,2]+=[center-cx,center-cy]
    if flip:
        m[0]*=-1
        m[0,2]+=2*center
    return m.astype('f')


def unit(x):
    z=x.reshape(len(x),-1).astype('f')
    z-=z.mean(1,keepdims=True)
    z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-6)
    return z


class Gallery:
    def __init__(self,masters):
        self.masters=masters.astype('f')/255
        self.poses=[(angle,flip) for flip in (False,True) for angle in ANGLES]
        views=[]
        for template in self.masters:
            for angle,flip in self.poses:
                m=affine(23.5,23.5,1.,angle,flip)
                im=cv2.warpAffine(template,m,(48,48))
                views.append(cv2.resize(im,(18,18),interpolation=cv2.INTER_AREA))
        self.views=unit(np.stack(views)).T.copy()

    def retrieve(self,observed,count,extra=None):
        views=[]
        for _,soft,(cx,cy,r) in observed:
            im=cv2.warpAffine(soft,affine(cx,cy,10/r),(48,48))
            views.append(cv2.resize(im,(18,18),interpolation=cv2.INTER_AREA))
        scores=(unit(np.stack(views)) @ self.views).reshape(len(views),len(self.masters),-1)
        best=scores.max(2)
        candidates=np.argpartition(-best,count,axis=1)[:,:count]
        if extra is not None:
            candidates=np.concatenate((candidates,extra),axis=1)
        orientations=scores[np.arange(len(views))[:,None],candidates].argmax(2)
        return candidates,orientations

    def refine(self,observation,classes,orientations):
        target,soft,(cx,cy,r)=observation
        # Allow off-frame pixels in the photograph by mapping every observed
        # pixel back to the full template rather than padding the observation.
        target=np.ascontiguousarray(target.astype('f'))
        sm=cv2.GaussianBlur(target,(3,3),.8)
        scores=[]
        for label,pose in zip(classes,orientations):
            angle,flip=self.poses[pose]
            # coarse template pose maps canonical -> observed orientation; its
            # inverse follows the image -> canonical convention used by ECC.
            orient=affine(23.5,23.5,1.,angle,flip)
            rough=affine(cx,cy,10/r)
            transform=(cv2.invertAffineTransform(orient) @ np.vstack((rough,[0,0,1]))).astype('f')
            master=self.masters[label]
            try:
                cc,m=cv2.findTransformECC(sm,master,transform.copy(),cv2.MOTION_AFFINE,
                    (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,22,.00008),None,3)
                if not np.isfinite(cc): m=transform
                s=np.linalg.svd(m[:,:2],compute_uv=False)
                if s[0]/s[1]>2.5 or s[1]<.48*10/r or s[0]>2.05*10/r: m=transform
            except (cv2.error,np.linalg.LinAlgError):
                m=transform
            proj=cv2.warpAffine(master,m,(32,32),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            # Profile out foreground/background intensity and blur level.
            best=-2.
            for sigma in (.45,1.15,2.0):
                signal=cv2.GaussianBlur(proj,(0,0),sigma)
                cc=cv2.matchTemplate(target,signal,cv2.TM_CCOEFF_NORMED)[0,0]
                best=max(best,float(cc))
            scores.append(best)
        return scores


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--top',type=int,default=10)
    parser.add_argument('--cnn',action='store_true')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    px,p,ids,y,test,_=load_pixels()
    train,val=split_rows(p)
    suff='full' if args.full else 'val'
    gallery=Gallery(np.load(ROOT/'data'/f'masters-{suff}.npy'))
    probe=bool(args.limit)
    if probe:
        selected,truth=image_examples(p[val],ids[val])
        ix=np.random.default_rng(SEED).permutation(len(truth))[:args.limit]
        selected,truth=selected[ix],truth[ix]-1
    else:
        selected=np.unique(test if args.full else p[val])
    extra=None
    if args.cnn:
        first=np.load(ROOT/'data'/f"shape-pred-{'test' if args.full else 'val'}.npz")
        loc=np.searchsorted(first['images'],selected)
        assert np.array_equal(first['images'][loc],selected)
        extra=first['indices'][loc,:8]
    all_labels,all_scores=[],[]
    with ThreadPoolExecutor(max_workers=5) as executor:
        for start in range(0,len(selected),128):
            rows=selected[start:start+128]
            obs=list(map(observe,px[rows,0]))
            labels,poses=gallery.retrieve(obs,args.top,None if extra is None else extra[start:start+len(rows)])
            scores=np.array(list(executor.map(gallery.refine,obs,labels,poses)),dtype='f')
            all_labels.append(labels)
            all_scores.append(scores)
            if start and start%4096==0: log(f"Registered {start}/{len(selected)} images")
    labels=np.concatenate(all_labels).astype(np.int16)
    scores=np.concatenate(all_scores)
    if probe:
        best=labels[np.arange(len(truth)),scores.argmax(1)]
        log(f"Retrieval recall {(labels==truth[:,None]).any(1).mean():.3%}; fitted recognition {(best==truth).mean():.3%}")
    name=f'register-{suff}'+(f'-probe{args.limit}' if probe else '')
    np.savez(ROOT/'data'/f'{name}.npz',images=selected,indices=labels,values=scores)


if __name__=='__main__':
    main()
