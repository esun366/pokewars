# png metadata check: any chunks beyond IHDR/IDAT/IEND, bit depth/colour type variety
import struct, glob, collections, pandas as pd
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
files = list(tr.noisy_image1[:1500]) + list(te.noisy_image1[:1500]); ch = collections.Counter(); hd = collections.Counter()
for f in files:
    d = open("data/" + f, "rb").read(); p = 8
    while p < len(d):
        n, t = struct.unpack(">I4s", d[p:p + 8]); ch[t] += 1
        if t == b"IHDR": hd[d[p + 8:p + 21]] += 1
        p += 12 + n
print(ch); print(hd)
