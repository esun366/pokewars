# shrink a probs file to each image's top-k ids so it fits a slow uplink; unpack rebuilds a dense P (zeros elsewhere)
# usage: topk_pack.py pack in.npz out.npz [k]  |  topk_pack.py unpack in.npz out.npz
import sys, numpy as np
mode, src, dst = sys.argv[1:4]
if mode == "pack":
    P = np.load(src)["P"].astype(np.float32); k = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    ix = np.argpartition(-P, k, 1)[:, :k]
    np.savez_compressed(dst, ix=ix.astype(np.int16), v=np.take_along_axis(P, ix, 1).astype(np.float16), n=P.shape[1])
else:
    z = np.load(src); P = np.zeros((len(z["ix"]), int(z["n"])), np.float16)
    np.put_along_axis(P, z["ix"].astype(np.int64), z["v"], 1); np.savez(dst, P=P)
