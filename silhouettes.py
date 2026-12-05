"""Extract class-specific silhouette examples from labeled course images."""
import cv2
import numpy as np
from scipy.ndimage import median_filter


def build_bank(pixels, images, labels, count=20):
    bank = np.zeros((1025, count, 48, 48), np.uint8)
    for label in np.unique(labels):
        raw = pixels[images[labels == label], 0]
        smooth = np.stack([cv2.medianBlur(im, 3) for im in raw])
        high, low = np.percentile(smooth, [85, 6], axis=(1,2)).astype(np.float32)
        contrast = np.maximum(high-low, 8)
        shape = (high[:,None,None]-smooth)/contrast[:,None,None]
        median_error = np.abs(raw.astype(np.float32)-smooth).mean(axis=(1,2)) / contrast
        soft_edges = ((shape > .18) & (shape < .80)).mean(axis=(1,2))
        positive = shape > .5
        border = (positive[:,0].sum(1)+positive[:,-1].sum(1)+positive[:,:,0].sum(1)+positive[:,:,-1].sum(1))
        quality = median_error + soft_edges + .022 * border - .00015 * positive.sum((1,2))
        for slot, i in enumerate(np.argsort(quality)[:count]):
            # Retain fine appendages by using the raw gray values after clipping
            # impulse noise, then map foreground to one and background to zero.
            rawf = raw[i].astype(np.float32)
            med = smooth[i].astype(np.float32)
            clean = np.where(np.abs(rawf-med)>np.maximum(42,contrast[i]*.54),med,rawf)
            soft = np.clip(((high[i]-clean)/contrast[i]-.22)/.57,0,1)
            m = cv2.moments(np.uint8(soft*255))
            cx,cy = m['m10']/m['m00'],m['m01']/m['m00']
            r = np.sqrt((m['mu20']+m['mu02'])/m['m00'])
            scale=10/max(r,1)
            affine=np.float32([[scale,0,23.5-scale*cx],[0,scale,23.5-scale*cy]])
            bank[label,slot]=np.uint8(255*cv2.warpAffine(soft,affine,(48,48),flags=cv2.INTER_LINEAR))
    return bank
