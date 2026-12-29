import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,csv
from exl import get
L=[r for r in csv.DictReader(open('/home/claude/wtf/research/fractal/labels.csv'))]
import os
F={'NAS':'NAS100','SPX':'US500','XAU':'XAUUSD','DAX':'GER40','GER':'GER40'}
for r in L:
    s=r['sym'];f=F.get(s,s);p=f'/home/claude/w/sec/{f}_s15.npz'
    try: t=pd.Timestamp(r['time'])
    except Exception: print('час?',r);continue
    if os.path.exists(p):
        z=np.load(p);d=pd.DataFrame({k:z['b'+k] for k in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();d=d[d.index.dayofweek<5]
    else: print('нема даних',s,t);continue
    tf=int(float(r['tf']));sd=int(r['side']);B={m:X.res(d,m) for m in X.CHECK};B={m:b for m,b in B.items() if len(b)>=70}
    q=X.signals(B,[m for m in X.ENTRY if m in B]);q=q[(q.sd==sd)&((q.now-t).abs()<=pd.Timedelta(minutes=max(3,tf)))]
    q=q.assign(k=(q.f!=tf)*100+(q.now-t).abs().dt.total_seconds()/60).sort_values('k')
    if not len(q): print('не знайшов сигнал',s,t,tf,sd,r['answer']);continue
    x=q.iloc[0];T=(d.index+pd.Timedelta(seconds=15)).values;j=np.searchsorted(T,np.datetime64(x.now),side='right');R=abs(x.e-x.sl);h,l=d.h.values[j:],d.l.values[j:]
    up,dn=((h-x.e)/R,(l-x.e)/R) if sd>0 else ((x.e-l)/R,(x.e-h)/R);st=np.flatnonzero(dn<=-1);k=st[0] if len(st) else len(up);print(r['answer'],s,t,tf,sd,'сигнал',x.f,x.now,'пік R',round(max(up[:k].max(),0),1) if k else 0,'стоп' if len(st) else 'ще без стопа')
