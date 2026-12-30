import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X
from bask import sec
L=[]
for s in('EURUSD','GBPUSD','XAUUSD','AUDUSD','NZDUSD','USDCAD','NAS100','US500','GER40'):
    z=np.load(f'/home/claude/rs2/data/{s}_now.npz');d=pd.DataFrame({c:z[c] for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t']*60,unit='s',utc=True)));a=sec(s);d=pd.concat([a[a.index<d.index[0]],d]);d=d[~d.index.duplicated()].sort_index();d=d[(d.index.dayofweek<5)&(d.o>0)];d.to_pickle(f'now_{s}.pkl')
    B={m:X.res(d,m) if m>1 else d for m in X.CHECK};B={m:b for m,b in B.items() if len(b)>=70};r=X.signals(B,[m for m in X.ENTRY if m in B]);r=r[(r.now>='2026-12-30')&(r.blk==0)&~r.sweep.astype(bool)].copy();r['s']=s
    pk=[]
    for x in r.itertuples(): w=d[d.index>=x.now];R=abs(x.e-x.sl);u=((w.h if x.sd>0 else -w.l)-x.sd*x.e)/R;v=((w.l if x.sd>0 else -w.h)-x.sd*x.e)/R;k=np.flatnonzero(v.values<=-1);k=k[0] if len(k) else len(u);pk.append((round(max(u.values[:k].max(),0),2) if k else 0,k<len(u)))
    r['pk']=[a for a,_ in pk];r['stop']=[b for _,b in pk];r['gap']=d.index.to_series().diff().max();L.append(r);print(s,d.index[0],d.index[-1],len(r))
r=pd.concat(L).sort_values('now');r['Rp']=(r.e-r.sl).abs()/r.e*100;print(r[['now','s','f','base','sd','e','sl','near','ztf','Rp','pk','stop']].round(5).to_string(index=False));r.to_pickle('today.pkl')
