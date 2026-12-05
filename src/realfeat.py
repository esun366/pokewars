# per-dex real features from pokeapi csvs: types, base stats, and the 18x18 type chart
import numpy as np, pandas as pd

def real_features():
    ty = pd.read_csv("ext/pokemon_types.csv"); ty = ty[ty.pokemon_id <= 1025]
    types = np.zeros((1026, 2), int)
    for r in ty.itertuples(): types[r.pokemon_id, r.slot - 1] = r.type_id
    st = pd.read_csv("ext/pokemon_stats.csv"); st = st[st.pokemon_id <= 1025]
    stats = np.zeros((1026, 6)); stats[st.pokemon_id, st.stat_id - 1] = st.base_stat
    ef = pd.read_csv("ext/type_efficacy.csv"); ef = ef[(ef.damage_type_id <= 18) & (ef.target_type_id <= 18)]
    chart = np.ones((19, 19)); chart[ef.damage_type_id, ef.target_type_id] = ef.damage_factor / 100
    return types, stats, chart

def effectiveness(types, chart):
    # eff[i, j]: best multiplier any type of i gets against all types of j (type 0 = none, neutral)
    def mult(t, j):
        m = chart[t, types[:, 0]].copy(); has2 = types[:, 1] > 0
        m[has2] *= chart[t, types[has2, 1]]
        return m
    per_type = np.stack([mult(t, None) for t in range(19)])  # (19 attack types, 1026 defenders)
    per_type[0] = 0
    return np.maximum(per_type[types[:, 0]], per_type[types[:, 1]])
