import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import SCORES_FILE, FACTORS_FILE, TABLES_FILE, OUT_DIR, ANCHOR_DATE
import pa07_core as C
from pa07_core import Panel, load, MODELS, SHORT, PER_YEAR, nw
P = Panel(load(SCORES_FILE, end=ANCHOR_DATE))
rows=[]
for m in MODELS:
    to=P.turnover(m,'Top 10',10).reindex(P.TD); to=to.fillna(to.mean())
    r=P.ret[m]['Top 10']
    for c in [0.0,0.222,0.40,0.60,0.80,1.00]:
        for vs,base in [('N500',P.idx[30]['N500']),('control',P.control)]:
            x=r-to*c-base; mu,se=nw(x)
            rows.append(dict(Model=SHORT[m],cost=c,vs=vs,pts=round(mu*PER_YEAR,2),t=round(mu/se,2)))
    # break-even
    for vs,base in [('N500',P.idx[30]['N500']),('control',P.control)]:
        a=np.nanmean(r-base); b=np.nanmean(to.reindex(r.index))
        rows.append(dict(Model=SHORT[m],cost='breakeven',vs=vs,pts=round(a/b,2),t=np.nan))
df=pd.DataFrame(rows); print(df.pivot_table(index=['Model','vs'],columns='cost',values='pts',aggfunc='first').to_string())
print(df[df.cost!='breakeven'].pivot_table(index=['Model','vs'],columns='cost',values='t',aggfunc='first').to_string())
df.to_csv(os.path.join(OUT_DIR, 'costs.csv'),index=False)
