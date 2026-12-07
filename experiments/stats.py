import numpy as np
c = np.load("cache.npz"); x = c["imgs"][:20000].reshape(20000,-1).astype(float)
q = np.percentile(x, [2,10,25,50,75,90,98], axis=1)
for i,p in enumerate([2,10,25,50,75,90,98]): print(p, np.percentile(q[i],[5,50,95]).round(1))
print("frac exactly 0", (x==0).mean(), "exactly 255", (x==255).mean())
# local noise: diff between horizontal neighbours
im = c["imgs"][:2000].astype(float); print("neighbour diff std", (im[:,:,1:]-im[:,:,:-1]).std())
