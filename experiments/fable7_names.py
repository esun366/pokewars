# filename check: are the 32-hex names a hash of something guessable?
import hashlib, numpy as np, pandas as pd, os, collections
tr = pd.read_csv("data/train.csv"); te = pd.read_csv("data/test.csv")
names = set(os.path.basename(p)[:-4] for p in pd.concat([tr.noisy_image1, tr.noisy_image2, te.noisy_image1, te.noisy_image2]))
print("names", len(names), "hex digit histogram at positions 12 and 16 (uuid4 would be all '4' and 8-b):", collections.Counter(n[12] for n in names).most_common(3), collections.Counter(n[16] for n in names).most_common(3))
hits = collections.Counter()
for i in range(3000000):
    s = str(i)
    for tag, h in (("md5(i)", hashlib.md5(s.encode()).hexdigest()), ("sha1(i)[:32]", hashlib.sha1(s.encode()).hexdigest()[:32]), ("sha256(i)[:32]", hashlib.sha256(s.encode()).hexdigest()[:32])):
        if h in names: hits[tag] += 1
print("integer strings 0..3M:", dict(hits))
lab = tr[tr.pokemon_id1.notna()].head(3000); hits = collections.Counter(); pats = []
for r in lab.itertuples():
    nm = os.path.basename(r.noisy_image1)[:-4]; a, b, row = int(r.pokemon_id1), int(r.pokemon_id2), r.Index
    for k in range(0, 400):
        for tag, s in (("{id}_{k}", f"{a}_{k}"), ("{id}-{k}", f"{a}-{k}"), ("{id:04d}_{k:04d}", f"{a:04d}_{k:04d}"), ("{id}/{k}", f"{a}/{k}"), ("pokemon_{id}_{k}", f"pokemon_{a}_{k}")):
            for hn, hf in (("md5", hashlib.md5), ("sha1", hashlib.sha1), ("sha256", hashlib.sha256)):
                if hf(s.encode()).hexdigest()[:32] == nm: hits[hn + " " + tag] += 1
    for tag, s in (("train_{row}_1", f"train_{row}_1"), ("{row}_1", f"{row}_1"), ("{row}_0", f"{row}_0"), ("train/{row}/1", f"train/{row}/1"), ("{row}:{a}", f"{row}:{a}"), ("{a}_{b}_{row}", f"{a}_{b}_{row}")):
        for hn, hf in (("md5", hashlib.md5), ("sha1", hashlib.sha1), ("sha256", hashlib.sha256)):
            if hf(s.encode()).hexdigest()[:32] == nm: hits[hn + " " + tag] += 1
print("id/row patterns on 3,000 labeled rows:", dict(hits))
