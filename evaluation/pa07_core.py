"""PA07 core: paper tables from Industry_Scores_E8_walkforward.parquet (no training)."""
import numpy as np, pandas as pd

HOLD = 30
PER_YEAR = 252 / HOLD
COST_RT = 0.40                      # % per round trip on the replaced fraction
MODELS = {'Momentum (L1)': 'L1', 'E7 (L1_MSALL)': 'L1_MSALL', 'E8 hybrid (L1+MS_ALL+LSTM)': 'h_LSTM',
          'LSTM alone': 'LSTM_only', 'Path LightGBM alone': 'LGBP_only'}
SHORT = {'Momentum (L1)': 'Momentum', 'E7 (L1_MSALL)': 'E7', 'E8 hybrid (L1+MS_ALL+LSTM)': 'Hybrid',
         'LSTM alone': 'LSTM', 'Path LightGBM alone': 'PathLGBM'}

def nw(x, lag=HOLD):
    x = pd.Series(x).dropna().values; n = len(x)
    if n < lag + 5: return (x.mean() if n else np.nan), np.nan
    e = x - x.mean(); s = (e @ e) / n
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean(), (np.sqrt(s / n) if s > 0 else np.nan)

def tl(x, lag=HOLD):
    m, se = nw(x, lag); return m / se if (se == se and se and se > 0) else np.nan

def ic_series(d, s, y, min_n=5):
    a = d.groupby('MTIMESTAMP')[s].rank(); b = d.groupby('MTIMESTAMP')[y].rank()
    t = pd.DataFrame({'day': d['MTIMESTAMP'].values, 'a': a.values, 'b': b.values}).dropna()
    t['a'] -= t.groupby('day')['a'].transform('mean'); t['b'] -= t.groupby('day')['b'].transform('mean')
    t['ab'], t['aa'], t['bb'] = t['a'] * t['b'], t['a'] ** 2, t['b'] ** 2
    g = t.groupby('day')[['ab', 'aa', 'bb']].sum(); n = t.groupby('day').size()
    ok = (n >= min_n) & (g['aa'] > 0) & (g['bb'] > 0)
    return (g['ab'] / np.sqrt(g['aa'] * g['bb']))[ok]

def load(path, end=None, start=None):
    D = pd.read_parquet(path)
    D = D[(D['N_ret'] > 0) & D['R30'].notna()].copy()
    if end is not None:   D = D[D['MTIMESTAMP'] <= pd.Timestamp(end)]
    if start is not None: D = D[D['MTIMESTAMP'] > pd.Timestamp(start)]
    return D.sort_values(['MTIMESTAMP', 'Industry']).reset_index(drop=True)

class Panel:
    def __init__(self, D):
        self.D = D
        self.TD = pd.DatetimeIndex(sorted(D['MTIMESTAMP'].unique()))
        f = D.groupby('MTIMESTAMP').first()
        self.year = f['Test_year'].reindex(self.TD); self.zone = f['Zone'].reindex(self.TD)
        self.regime = f['Regime_N500'].reindex(self.TD)
        self.idx = {h: {t: f[f'{t}_{h}'].reindex(self.TD) for t in ('N500', 'N50')} for h in (5, 10, 20, 30, 60)}
        self.ret, self.mem, self.ic = {}, {}, {}
        for m, sc in MODELS.items():
            self.ret[m], self.mem[m] = self.pick(sc)
            self.ic[m] = ic_series(D, sc, 'R30').reindex(self.TD)
        self.control = D.groupby('MTIMESTAMP')['R30'].mean().reindex(self.TD)

    def pick(self, sc, rc='R30', ks=(3, 5, 10, 20)):
        x = self.D.loc[self.D[rc].notna() & self.D[sc].notna(), ['MTIMESTAMP', 'Industry', sc, rc]]
        rd = x.groupby('MTIMESTAMP')[sc].rank(ascending=False, method='first')
        ra = x.groupby('MTIMESTAMP')[sc].rank(ascending=True, method='first')
        ret, mem = pd.DataFrame(index=self.TD), {}
        for k in ks:
            sel = rd <= k
            ret[f'Top {k}'] = x.loc[sel, rc].groupby(x.loc[sel, 'MTIMESTAMP']).mean()
            mem[f'Top {k}'] = x.loc[sel, ['MTIMESTAMP', 'Industry']]
        sel = ra <= 10
        ret['Bottom 10'] = x.loc[sel, rc].groupby(x.loc[sel, 'MTIMESTAMP']).mean()
        mem['Bottom 10'] = x.loc[sel, ['MTIMESTAMP', 'Industry']]
        return ret, mem

    def turnover(self, m, b='Top 10', k=10):
        W = (self.mem[m][b].assign(w=1.0 / k).pivot(index='MTIMESTAMP', columns='Industry', values='w')
             .reindex(self.TD).fillna(0.0))
        return (0.5 * (W - W.shift(HOLD)).abs().sum(axis=1)).iloc[HOLD:]

    def hold_stats(self, v, b, h=HOLD):
        rows = []
        for off in range(h):
            dd = self.TD[off::h]; a, c = v.reindex(dd), b.reindex(dd); ok = a.notna() & c.notna()
            a, c = a[ok].values / 100.0, c[ok].values / 100.0
            if len(a) < 3: continue
            yrs = len(a) * h / 252
            ga, gc = np.r_[1.0, np.cumprod(1 + a)], np.r_[1.0, np.cumprod(1 + c)]
            ex = a - c; vc = np.var(c, ddof=1); beta = np.cov(a, c, ddof=1)[0, 1] / vc if vc > 0 else np.nan
            rows.append({'CAGR %': (ga[-1] ** (1 / yrs) - 1) * 100, 'Index CAGR %': (gc[-1] ** (1 / yrs) - 1) * 100,
                         'MaxDD %': (ga / np.maximum.accumulate(ga) - 1).min() * 100,
                         'Index MaxDD %': (gc / np.maximum.accumulate(gc) - 1).min() * 100,
                         'Sharpe': a.mean() / a.std(ddof=1) * np.sqrt(252 / h),
                         'Index Sharpe': c.mean() / c.std(ddof=1) * np.sqrt(252 / h),
                         'Info ratio': ex.mean() / ex.std(ddof=1) * np.sqrt(252 / h),
                         'CAPM alpha pts/yr': (a.mean() - beta * c.mean()) * 100 * 252 / h, 'Beta': beta})
        return pd.DataFrame(rows).mean()

    def ex(self, m, b='Top 10', vs='N500', cost=False):
        r = self.ret[m][b]
        if cost:
            r = r - self.turnover(m, b, int(b.split()[-1])).reindex(self.TD).fillna(self.turnover(m, b, int(b.split()[-1])).mean()) * COST_RT
        base = self.control if vs == 'control' else self.idx[30][vs]
        return r - base
