"""Fig 6: cumulative daily rank IC of Momentum, E7 and the Hybrid over the 8 pinned test years."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import SCORES_FILE, OUT_DIR, ANCHOR_DATE
from pa07_core import Panel, load
OUT = sys.argv[1] if len(sys.argv) > 1 else OUT_DIR
P = Panel(load(SCORES_FILE, end=ANCHOR_DATE))
C = {'Hybrid': '#257de0', 'Momentum': '#f47230', 'E7': '#00b894'}
LS = {'Hybrid': '-', 'Momentum': '--', 'E7': '-.'}
KEY = {'Hybrid': 'E8 hybrid (L1+MS_ALL+LSTM)', 'E7': 'E7 (L1_MSALL)', 'Momentum': 'Momentum (L1)'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
                     'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666', 'axes.linewidth': 0.6,
                     'xtick.color': '#444444', 'ytick.color': '#444444', 'grid.color': '#dddddd', 'grid.linewidth': 0.5,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
W = 174 / 25.4
fig, ax = plt.subplots(figsize=(W, 2.9))
zones = P.zone
for z, shade in [('VALIDATION', '#f2f2f2'), ('OOS', '#e6e6e6')]:
    d = zones[zones == z].index
    ax.axvspan(d.min(), d.max(), color=shade, lw=0, zorder=0)
    ax.text(d.min() + (d.max() - d.min()) / 2, 0.97, z, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8, color='#444444')
d = zones[zones.str.startswith('TRAINING')].index
ax.text(d.min() + (d.max() - d.min()) / 2, 0.97, 'TRAINING (pseudo-OOS)', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8, color='#444444')
out = {}
for lab in ['Hybrid', 'E7', 'Momentum']:
    ic = P.ic[KEY[lab]].reindex(P.TD).fillna(0)
    cum = ic.cumsum()
    out[lab] = (cum.iloc[-1], P.ic[KEY[lab]].mean())
    ax.plot(cum.index, cum.values, color=C[lab], ls=LS[lab], lw=1.5, label=f"{lab} (mean IC {P.ic[KEY[lab]].mean():.3f})", zorder=3)
ax.axhline(0, color='#666666', lw=0.6)
ax.set_ylabel('Cumulative daily rank IC')
ax.grid(axis='y'); ax.set_xlim(P.TD.min(), P.TD.max())
ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.9), frameon=False)
for ext in ('pdf', 'eps'):
    fig.savefig(f'{OUT}/Fig6.{ext}', bbox_inches='tight')
fig.savefig(f'{OUT}/Fig6.png', dpi=600, bbox_inches='tight')
print(out)
# share of the Hybrid-minus-Momentum cumulative gap built in each zone
g = (P.ic[KEY['Hybrid']] - P.ic[KEY['Momentum']]).reindex(P.TD).fillna(0)
print(g.groupby(zones.str.split().str[0]).sum().round(2), round(g.sum(), 2))
g2 = (P.ic[KEY['Hybrid']] - P.ic[KEY['E7']]).reindex(P.TD).fillna(0)
print(g2.groupby(zones.str.split().str[0]).sum().round(2), round(g2.sum(), 2))
