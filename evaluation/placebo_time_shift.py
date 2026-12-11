"""Time-shift placebo: each model's own daily industry scores, moved in time by k sessions (circular),
so score persistence, turnover and industry coverage are kept but the link between score and future return is broken."""
import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import SCORES_FILE, FACTORS_FILE, TABLES_FILE, OUT_DIR, ANCHOR_DATE
from pa07_core import Panel, load, MODELS, SHORT, PER_YEAR
P = Panel(load(SCORES_FILE, end=ANCHOR_DATE))
R = P.D.pivot(index='MTIMESTAMP', columns='Industry', values='R30').reindex(P.TD)
N500 = P.idx[30]['N500'].values; CTRL = P.control.values
n = len(P.TD); rng = np.random.default_rng(2026)
shifts = rng.choice(np.arange(252, n - 252), size=1000, replace=False)
def top10_mean(S, Rv):
    S = np.where(np.isnan(Rv), np.nan, S)
    out = np.full(S.shape[0], np.nan)
    for i in range(S.shape[0]):
        s = S[i]; ok = ~np.isnan(s)
        if ok.sum() < 10: continue
        idx = np.where(ok)[0][np.argsort(-s[ok], kind='stable')[:10]]
        out[i] = Rv[i, idx].mean()
    return out
Rv = R.values; rows = []
for m, sc in MODELS.items():
    S = P.D.pivot(index='MTIMESTAMP', columns='Industry', values=sc).reindex(P.TD)[R.columns].values
    real = np.nanmean(top10_mean(S, Rv) - N500) * PER_YEAR
    sims = np.array([np.nanmean(top10_mean(np.roll(S, k, axis=0), Rv) - N500) * PER_YEAR for k in shifts])
    rows.append(dict(Model=SHORT[m], real=real, mean=sims.mean(), sd=sims.std(ddof=1), p95=np.percentile(sims, 95),
                     mx=sims.max(), beaten=(sims < real).mean() * 100, z=(real - sims.mean()) / sims.std(ddof=1),
                     ctrl=np.nanmean(CTRL - N500) * PER_YEAR))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, 'shift_placebo.csv'), index=False)
