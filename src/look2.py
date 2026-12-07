import numpy as np
from PIL import Image
def g(path):
    im = Image.open(path).convert("RGBA"); bg = Image.new("RGBA", im.size, (255,255,255,255)); bg.alpha_composite(im)
    bb = im.getbbox(); return np.array(bg.convert("L").crop(bb).resize((32,32)))
row1 = np.concatenate([g(f"ext/sprites/{i}.png") for i in (1,4,7,25,150,151,384,1000)],1)
row2 = np.concatenate([g(f"ext/art/{i}.png") for i in (1,4,7,25,150,151,384,1000)],1)
Image.fromarray(np.concatenate([row1,row2])).resize((1024,256), Image.NEAREST).save("look2.png")
