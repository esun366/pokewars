"""Register several labeled views of each sprite to estimate its clean shape."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from train import ROOT, log


def normalized(a):
    a=a.astype(np.float32)-a.mean()
    return a/(np.linalg.norm(a)+1e-8)


def align_class(views):
    n=views.shape[-1]
    center=((n-1)/2,(n-1)/2)
    candidates=[cv2.getRotationMatrix2D(center,angle,1).astype('f') for angle in (-60,-30,0,30,60)]
    ref=views[0].astype('f')/255
    for iteration in range(2):
        ref_norm=normalized(ref)
        aligned=[]
        for view in views:
            source=view.astype('f')/255
            potential=[]
            for flip in [False,True]:
                img=np.ascontiguousarray(source[:,::-1] if flip else source)
                for m in candidates:
                    warp=cv2.warpAffine(img,m,(n,n),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
                    potential.append(((normalized(warp)*ref_norm).sum(),flip,m))
            best=(-1,None)
            for _,flip,m in sorted(potential,key=lambda v:-v[0])[:2]:
                img=np.ascontiguousarray(source[:,::-1] if flip else source)
                try:
                    cc,mat=cv2.findTransformECC(ref,img,m.copy(),cv2.MOTION_AFFINE,
                                                (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,28,.00004),
                                                None,3)
                except cv2.error:
                    continue
                sv=np.linalg.svd(mat[:,:2],compute_uv=False)
                if sv.min()<.65 or sv.max()>1.55: continue
                warp=cv2.warpAffine(img,mat,(n,n),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
                corr=(normalized(warp)*ref_norm).sum()
                if corr>best[0]:
                    best=corr,warp
            if best[0]>.72:
                aligned.append(best)
        if not aligned: break
        aligned.sort(key=lambda item:-item[0])
        ref=np.median(np.stack([im for _,im in aligned[:14]]),axis=0).astype('f')
    return np.uint8(255*np.clip((ref-.13)/.74,0,1))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    suffix='full' if args.full else 'val'
    bank=np.load(ROOT/'data'/f'silhouettes-{suffix}.npy')
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        masters=np.stack(list(pool.map(align_class,bank)))
    np.save(ROOT/'data'/f'masters-{suffix}.npy',masters)
    log(f"Registered {len(bank)} class templates")
