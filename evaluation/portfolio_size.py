import sys, numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from config import SCORES_FILE, FACTORS_FILE, TABLES_FILE, OUT_DIR, ANCHOR_DATE
from pa07_core import Panel, load, MODELS, SHORT, PER_YEAR, nw
P = Panel(load(SCORES_FILE, end=ANCHOR_DATE))
rows=[]
for m in MODELS:
    for b in ['Top 5','Top 10','Top 20']:
        r={'Model':SHORT[m],'K':b}
        for vs in ['N500','control']:
            x=P.ex(m,b,vs); mu,se=nw(x); r[f'{vs} pts']=round(mu*PER_YEAR,2); r[f'{vs} t']=round(mu/se,2)
        mom=P.ret['Momentum (L1)'][b]; d=P.ret[m][b]-mom; mu,se=nw(d); r['vsMom pts']=round(mu*PER_YEAR,2); r['vsMom t']=round(mu/se,2) if se==se and se>0 else np.nan
        rows.append(r)
df=pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv(os.path.join(OUT_DIR, 'topk.csv'),index=False)
