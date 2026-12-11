import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import SCORES_FILE, FACTORS_FILE, TABLES_FILE, OUT_DIR, ANCHOR_DATE
from pa07_core import Panel, load, PER_YEAR
P = Panel(load(SCORES_FILE, end=ANCHOR_DATE))
rng = np.random.default_rng(2026); Dp = P.D[['MTIMESTAMP', 'R30']].copy(); sims = []
for _ in range(1000):
    Dp['u'] = rng.random(len(Dp)); sel = Dp.groupby('MTIMESTAMP')['u'].rank(method='first') <= 10
    sims.append((Dp.loc[sel].groupby('MTIMESTAMP')['R30'].mean().reindex(P.TD) - P.idx[30]['N500']).mean())
s = np.array(sims) * PER_YEAR
print(s.mean(), s.std(ddof=1), np.percentile(s, 95), s.max())
