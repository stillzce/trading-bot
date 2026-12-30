import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
rd=lambda f:(lambda d:d.set_axis(X.to_ny(pd.to_datetime(d.index,unit='ms',utc=True))))(pd.read_csv(f'/home/claude/rs2/data/now_XAUUSD_{f}.csv',index_col='t'))
b=rd('10SEC_B');m=rd('1MIN_B');b=b[~b.index.duplicated()];T0=pd.Timestamp('2026-01-01');AG={'o':'first','h':'max','l':'min','c':'last'}
nm={};B={}
for sec in(10,20,30,40,50,60,120,180,240,300,600,900,1800):
    if sec<60: k=b.index.normalize()+pd.to_timedelta(((b.index-b.index.normalize())//pd.Timedelta(seconds=sec))*sec,unit='s');x=b.groupby(k).agg(AG)
    else: x=X.res(m,sec//60) if sec>60 else m
    x.index=T0+(x.index-T0)*6;B[sec//10]=x;nm[sec//10]=f'S{sec}' if sec<60 else f'M{sec//60}'
X.STD=set(B);r=X.signals(B,[u for u in B if u<=30],since=np.datetime64(T0+(pd.Timestamp('2026-12-30 09:40')-T0)*6));r['rt']=(T0+(pd.DatetimeIndex(r.now)-T0)/6).round('1s');r['f']=r.f.map(nm);r['base']=r.base.map(nm)
print(r[['rt','f','base','sd','e','sl','blk','near','sweep']].round(2).to_string());print(b['2026-12-30 09:59:30':'2026-12-30 10:03:00'].round(2).to_string())
