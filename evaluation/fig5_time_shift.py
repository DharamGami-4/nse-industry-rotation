import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import SCORES_FILE, FACTORS_FILE, TABLES_FILE, OUT_DIR, ANCHOR_DATE
from pa07_core import Panel, load, PER_YEAR
OUT = sys.argv[1] if len(sys.argv) > 1 else OUT_DIR
P = Panel(load(SCORES_FILE, end=ANCHOR_DATE))
R = P.D.pivot(index='MTIMESTAMP', columns='Industry', values='R30').reindex(P.TD); Rv = R.values
N500 = P.idx[30]['N500'].values; n = len(P.TD)
shifts = np.random.default_rng(2026).choice(np.arange(252, n - 252), size=1000, replace=False)
def top10(S):
    S = np.where(np.isnan(Rv), np.nan, S); out = np.full(n, np.nan)
    for i in range(n):
        s = S[i]; ok = ~np.isnan(s)
        if ok.sum() < 10: continue
        idx = np.where(ok)[0][np.argsort(-s[ok], kind='stable')[:10]]; out[i] = Rv[i, idx].mean()
    return np.nanmean(out - N500) * PER_YEAR
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
                     'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
                     'axes.linewidth': 0.6, 'xtick.color': '#444444', 'ytick.color': '#444444', 'pdf.fonttype': 42, 'ps.fonttype': 42})
W = 174 / 25.4
fig, axs = plt.subplots(1, 2, figsize=(W, 2.5), sharey=True)
res = {}
for ax, (lab, sc, col, ls, tag) in zip(axs, [('Momentum', 'L1', '#f47230', '--', '(a)'), ('Hybrid', 'h_LSTM', '#257de0', '-', '(b)')]):
    S = P.D.pivot(index='MTIMESTAMP', columns='Industry', values=sc).reindex(P.TD)[R.columns].values
    real = top10(S); sims = np.array([top10(np.roll(S, k, axis=0)) for k in shifts]); p95 = np.percentile(sims, 95)
    res[lab] = (real, sims.mean(), sims.std(ddof=1), p95, (sims >= real).mean())
    ax.hist(sims, bins=np.arange(3, 16.01, 0.4), color='#bbbbbb', edgecolor='white', lw=0.3, zorder=2)
    ax.axvline(p95, color='#666666', ls=':', lw=1.0); ax.axvline(real, color=col, ls=ls, lw=1.6, zorder=3)
    ax.text(p95 - 0.15, 0.97, f'95th pct\n{p95:.1f}', transform=ax.get_xaxis_transform(), fontsize=7.5, ha='right', va='top', color='#444444')
    ax.text(real + 0.15, 0.97, f'{lab}\n{real:.1f}', transform=ax.get_xaxis_transform(), fontsize=7.5, ha='left', va='top', color='#191919')
    ax.text(0.0, 1.02, tag, transform=ax.transAxes, fontsize=9, fontweight='bold', ha='left', va='bottom')
    ax.set_xlim(3, 16.5); ax.set_xlabel('Top-10 excess over NIFTY 500 (pts/yr)')
axs[0].set_ylabel('Time-shifted runs')
fig.tight_layout()
for ext in ('pdf', 'eps'): fig.savefig(f'{OUT}/Fig5.{ext}', bbox_inches='tight')
fig.savefig(f'{OUT}/Fig5.png', dpi=600, bbox_inches='tight')
print(res)
