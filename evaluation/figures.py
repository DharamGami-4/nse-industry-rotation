"""Result figures for the KAIS manuscript, from the record-run scores (same window and code as PA07)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import SCORES_FILE, FACTORS_FILE, TABLES_FILE, OUT_DIR, ANCHOR_DATE
from pa07_core import Panel, load, MODELS, PER_YEAR, HOLD

OUT = sys.argv[1] if len(sys.argv) > 1 else OUT_DIR
SCORES = SCORES_FILE
P = Panel(load(SCORES, end=ANCHOR_DATE))
X = pd.read_excel(TABLES_FILE, sheet_name=None)

# Print-safe identity: palette slots 1-3 + neutral greys, always paired with line style / hatch
C = {'Hybrid': '#257de0', 'Momentum': '#f47230', 'E7': '#00b894', 'Control': '#666666', 'NIFTY 500': '#191919'}
LS = {'Hybrid': '-', 'Momentum': '--', 'E7': '-.', 'Control': ':', 'NIFTY 500': '-'}
HATCH = {'Hybrid': '', 'Momentum': '////', 'E7': '....'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial', 'DejaVu Sans'],
                     'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.linewidth': 0.6, 'xtick.color': '#444444', 'ytick.color': '#444444',
                     'grid.color': '#dddddd', 'grid.linewidth': 0.5, 'pdf.fonttype': 42, 'ps.fonttype': 42})
W = 174 / 25.4  # full text width, inches


def save(fig, name):
    for ext in ('pdf', 'eps'):
        fig.savefig(f'{OUT}/{name}.{ext}', bbox_inches='tight')
    fig.savefig(f'{OUT}/{name}.png', dpi=600, bbox_inches='tight')
    plt.close(fig)


def wealth(v):
    """Average of the 30 staggered non-overlapping chains (as in the CAGR of Table 1), on the calendar."""
    logs = []
    for off in range(HOLD):
        dd = P.TD[off::HOLD]
        a = v.reindex(dd).fillna(0) / 100.0
        w = pd.Series(np.cumsum(np.log1p(a.values)), index=dd)
        logs.append(w.reindex(P.TD).ffill().fillna(0))
    return np.exp(pd.concat(logs, axis=1).mean(axis=1))


# ---------------- Fig 2: growth of 1 rupee
series = {'Hybrid': P.ret['E8 hybrid (L1+MS_ALL+LSTM)']['Top 10'], 'Momentum': P.ret['Momentum (L1)']['Top 10'],
          'Control': P.control, 'NIFTY 500': P.idx[30]['N500']}
fig, ax = plt.subplots(figsize=(W, 2.9))
zones = P.zone
for z, shade in [('VALIDATION', '#f2f2f2'), ('OOS', '#e6e6e6')]:
    d = zones[zones == z].index
    if len(d):
        ax.axvspan(d.min(), d.max(), color=shade, lw=0, zorder=0)
        ax.text(d.min() + (d.max() - d.min()) / 2, 0.97, z if z == 'OOS' else 'VALIDATION', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=8, color='#444444')
d = zones[zones.str.startswith('TRAINING')].index
ax.text(d.min() + (d.max() - d.min()) / 2, 0.97, 'TRAINING (pseudo-OOS)', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=8, color='#444444')
ends = {}
for k, v in series.items():
    w = wealth(v)
    ax.plot(w.index, w.values, color=C[k], ls=LS[k], lw=1.5 if k in ('Hybrid', 'Momentum') else 1.2, label=k, zorder=3)
    ends[k] = w.iloc[-1]
ax.set_yscale('log')
ax.set_yticks([1, 2, 3, 5, 8]); ax.set_yticklabels(['1', '2', '3', '5', '8']); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_ylabel('Growth of 1 rupee (log scale)')
ax.grid(axis='y'); ax.set_xlim(P.TD.min(), P.TD.max())
ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.9), frameon=False, ncol=1)
save(fig, 'Fig2')
print('Fig2 end values', {k: round(v, 2) for k, v in ends.items()})

# ---------------- Fig 3: score groups (deciles) against the control
T6 = X['T6_deciles_vs_control'].set_index('Model')
cols = [f'D{i}' for i in range(1, 11)]
fig, ax = plt.subplots(figsize=(W * 0.62, 2.6))
xs = np.arange(10); bw = 0.38
for j, (lab, key) in enumerate([('Momentum', 'Momentum (L1)'), ('Hybrid', 'E8 hybrid (L1+MS_ALL+LSTM)')]):
    vals = T6.loc[key, cols].values.astype(float)
    ax.bar(xs + (j - 0.5) * (bw + 0.02), vals, bw, color=C[lab], hatch=HATCH[lab], edgecolor='white', lw=0.4, label=lab, zorder=3)
ax.axhline(0, color='#666666', lw=0.6)
ax.set_xticks(xs); ax.set_xticklabels([f'D{i}' for i in range(1, 11)])
ax.set_xlabel('Score group (D1 = lowest score, D10 = highest)')
ax.set_ylabel('Return minus control (pts/yr)')
ax.grid(axis='y'); ax.legend(frameon=False, loc='upper left')
save(fig, 'Fig4')

# ---------------- Fig 4: by test year, (a) top-10 minus control, (b) mean rank IC
T3 = X['T3_by_year']
yrs = [y.replace('Oct ', '').replace('-', '–') for y in T3['Test year']]
fig, axs = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True)
xs = np.arange(len(yrs)); bw = 0.26
for j, lab in enumerate(['Momentum', 'E7', 'Hybrid']):
    axs[0].bar(xs + (j - 1) * (bw + 0.01), T3[f'{lab} vs control'], bw, color=C[lab], hatch=HATCH[lab], edgecolor='white', lw=0.4, label=lab, zorder=3)
    axs[1].bar(xs + (j - 1) * (bw + 0.01), T3[f'{lab} IC'], bw, color=C[lab], hatch=HATCH[lab], edgecolor='white', lw=0.4, zorder=3)
for a, yl, tag in [(axs[0], 'Top 10 minus control (pts/yr)', '(a)'), (axs[1], 'Mean daily rank IC', '(b)')]:
    a.axhline(0, color='#666666', lw=0.6); a.grid(axis='y'); a.set_ylabel(yl)
    a.text(-0.08, 1.02, tag, transform=a.transAxes, fontsize=9, fontweight='bold', va='bottom')
for b in (2.5, 5.5):
    for a in axs:
        a.axvline(b, color='#999999', lw=0.6, ls=':')
for xm, z in [(1, 'TRAINING'), (4, 'VALIDATION'), (6.5, 'OOS')]:
    axs[0].text(xm, 1.0, z, transform=axs[0].get_xaxis_transform(), ha='center', va='bottom', fontsize=8, color='#444444')
axs[1].set_xticks(xs); axs[1].set_xticklabels(['Oct ' + y.replace('–', '–Oct ') for y in yrs], fontsize=7.5)
axs[0].legend(frameon=False, ncol=3, loc='upper left', bbox_to_anchor=(0, 0.98))
fig.tight_layout()
save(fig, 'Fig3')

# ---------------- Fig 5: placebo distribution (same draws as Table 7)
rng = np.random.default_rng(2026); Dp = P.D[['MTIMESTAMP', 'R30']].copy(); sims = []
for _ in range(1000):
    Dp['u'] = rng.random(len(Dp)); sel = Dp.groupby('MTIMESTAMP')['u'].rank(method='first') <= 10
    sims.append((Dp.loc[sel].groupby('MTIMESTAMP')['R30'].mean().reindex(P.TD) - P.idx[30]['N500']).mean())
sims = np.array(sims) * PER_YEAR
fig, ax = plt.subplots(figsize=(W * 0.62, 2.5))
ax.hist(sims, bins=40, color='#bbbbbb', edgecolor='white', lw=0.3, zorder=2)
ax.text(4.7, 0.96, 'Random top-10 lists\n(1,000 runs)', transform=ax.get_xaxis_transform(), fontsize=7.5, ha='left', va='top', color='#444444')
for lab, key, yy, side in [('Momentum', 'Momentum (L1)', 0.90, 'left'), ('E7', 'E7 (L1_MSALL)', 0.72, 'right'), ('Hybrid', 'E8 hybrid (L1+MS_ALL+LSTM)', 0.90, 'right')]:
    v = P.ex(key).mean() * PER_YEAR
    ax.axvline(v, color=C[lab], ls=LS[lab], lw=1.5, zorder=3)
    ax.text(v + (0.12 if side == 'right' else -0.12), yy, f'{lab}\n{v:.1f}', transform=ax.get_xaxis_transform(), fontsize=7.5,
            color='#191919', va='center', ha='left' if side == 'right' else 'right')
p95 = np.percentile(sims, 95)
ax.axvline(p95, color='#666666', ls=':', lw=1.0)
ax.text(p95 + 0.12, 0.5, f'95th\npercentile\n{p95:.1f}', transform=ax.get_xaxis_transform(), fontsize=7.5, ha='left', va='center', color='#444444')
ax.set_xlabel('Top-10 excess over NIFTY 500 (pts/yr)'); ax.set_ylabel('Placebo runs')
ax.set_xlim(4.5, 15.8)
save(fig, 'Fig5')
print('placebo mean pts/yr', round(sims.mean(), 2), 'p95', round(p95, 2), 'max', round(sims.max(), 2))
