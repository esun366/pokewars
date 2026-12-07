# do classifier errors concentrate on species that have alternate forms in pokeapi (ids > 10000)?
import sys, numpy as np, pandas as pd
S = sys.argv[1]; pk = pd.read_csv("ext/pokemon.csv"); f = pk[pk.id > 10000]
nform = f.groupby("species_id").size().reindex(range(1, 1026), fill_value=0).values
mp = np.load("mapping.npz"); dex = np.zeros(1026, int); dex[mp["anon"]] = mp["dex"]
E = np.load(S + "/ens6.npy"); h = np.load(S + "/hold.npz"); hi, hid = h["hi"], h["hid"]
for nm, P in (("ens6", E[hi]), ("s191", np.load("probs_s191_split_locfit2.npz")["P"][hi])):
    wrong = P.argmax(1) != hid; nf = nform[dex[hid] - 1]
    print(nm, "species with forms: %d of 1025; images %.3f" % ((nform > 0).sum(), (nf > 0).mean()))
    for lo, hi_ in ((0, 0), (1, 1), (2, 2), (3, 99)):
        m = (nf >= lo) & (nf <= hi_); print("  forms %d-%d: images %d, error %.4f, share of errors %.3f" % (lo, hi_, m.sum(), wrong[m].mean(), wrong[m].sum() / wrong.sum()))
    kinds = {}
    for _, r in f.iterrows():
        k = "mega" if "-mega" in r.identifier else "gmax" if "-gmax" in r.identifier else "alola" if "-alola" in r.identifier else "galar" if "-galar" in r.identifier else "hisui" if "-hisui" in r.identifier else "paldea" if "-paldea" in r.identifier else "totem" if "-totem" in r.identifier else "other"
        kinds.setdefault(k, set()).add(r.species_id)
    for k, s in kinds.items():
        m = np.isin(dex[hid], list(s)); print("  kind %-6s species %3d images %5d error %.4f" % (k, len(s), m.sum(), wrong[m].mean()))
