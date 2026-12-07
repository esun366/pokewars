import sys, numpy as np, torch
sys.argv = ["x", "0"]
src_code = open("src/synth.py").read().split("from classify_net")[0]
exec(src_code)
from PIL import Image
x, _ = render(16); x = (x[:, 0].cpu().numpy() * 255).astype(np.uint8)
c = np.load("cache.npz"); real = c["imgs"][np.random.RandomState(1).choice(200000, 16)]
grid = np.concatenate([np.concatenate(list(x[:8]), 1), np.concatenate(list(x[8:]), 1), np.concatenate(list(real[:8]), 1), np.concatenate(list(real[8:]), 1)])
Image.fromarray(grid).resize((1024, 512), Image.NEAREST).save("look3.png")
