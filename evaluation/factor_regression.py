import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import SCORES_FILE, FACTORS_FILE, TABLES_FILE, OUT_DIR, ANCHOR_DATE
from pa07_core import Panel, load, MODELS, SHORT, PER_YEAR, HOLD
P = Panel(load(SCORES_FILE, end=ANCHOR_DATE))
F = pd.read_csv(FACTORS_FILE, parse_dates=['Date'], na_values='NA').set_index('Date').loc['2018-01-01':]/100
F['MKT_RET']=F.MF+F.RF
fi=F.index; td=P.TD
def fwd(col, start_shift):
    g=np.log1p(F[col]) if col in ('MKT_RET','RF') else None
    out={}
    for d in td:
        i=fi.get_indexer([d])[0]
        a=i+start_shift; b=a+HOLD
        if i<0 or b>len(fi): continue
        if col in ('MKT_RET','RF'): out[d]=np.expm1(np.log1p(F[col].iloc[a:b]).sum())
        else: out[d]=np.prod(1+F[col].iloc[a:b])-1
    return pd.Series(out)*100
n500=P.idx[30]['N500']
for sh in [1,2,3]:   # alignment check: shift 2 should correlate best with NIFTY 500
    s=fwd('MKT_RET',sh); print('shift',sh,'corr with N500_30',round(s.corr(n500.reindex(s.index)),4))
SH = int(sys.argv[1]) if len(sys.argv) > 1 else 2   # 2 = returns from T+1 close to T+31 close, as in PA05 v4.2
X=pd.DataFrame({k:fwd(k,SH) for k in ['MKT_RET','RF','SMB','HML','WML']})
X['MKT']=X.MKT_RET-X.RF
X=X.dropna(); print('obs days',len(X),X.index.min().date(),X.index.max().date())
def nwols(y,Xm,lag=HOLD):
    Xc=np.column_stack([np.ones(len(Xm)),Xm]); b=np.linalg.lstsq(Xc,y,rcond=None)[0]; e=y-Xc@b; n=len(y)
    XtXi=np.linalg.inv(Xc.T@Xc); S=(Xc*e[:,None]).T@(Xc*e[:,None])/n
    for k in range(1,lag+1):
        w=1-k/(lag+1); G=(Xc[k:]*e[k:,None]).T@(Xc[:-k]*e[:-k,None])/n; S+=w*(G+G.T)
    V=n*XtXi@S@XtXi; se=np.sqrt(np.diag(V)); r2=1-e.var()/y.var()
    return b,se,r2
rows=[]
series={SHORT[m]:P.ret[m]['Top 10'] for m in MODELS}; series['Control']=P.control
for name,r in series.items():
    for spec,cols in [('CAPM',['MKT']),('4F',['MKT','SMB','HML','WML'])]:
        y=(r.reindex(X.index)-X.RF).values; ok=~np.isnan(y)
        b,se,r2=nwols(y[ok],X[cols].values[ok])
        row=dict(port=name,spec=spec,alpha=b[0]*PER_YEAR,t_alpha=b[0]/se[0],R2=r2)
        for j,c in enumerate(cols): row[c]=b[j+1]; row['t_'+c]=b[j+1]/se[j+1]
        rows.append(row)
    if name!='Control':
        y=(r.reindex(X.index)-P.control.reindex(X.index)).values; ok=~np.isnan(y)
        b,se,r2=nwols(y[ok],X[['MKT','SMB','HML','WML']].values[ok])
        row=dict(port=name+' minus control',spec='4F',alpha=b[0]*PER_YEAR,t_alpha=b[0]/se[0],R2=r2)
        for j,c in enumerate(['MKT','SMB','HML','WML']): row[c]=b[j+1]; row['t_'+c]=b[j+1]/se[j+1]
        rows.append(row)
df=pd.DataFrame(rows).round(3); pd.set_option('display.width',250); print(df.to_string(index=False))
df.to_csv(os.path.join(OUT_DIR, 'factor_regression.csv'),index=False)
