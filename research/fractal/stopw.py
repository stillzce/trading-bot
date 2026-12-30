import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
K=(1,1.5,2,3,4);TS=(.5,1,2,3);d=pd.read_pickle('d720.pkl');out=[]
def ev(H,L,O,C,g,e,sl,st_mult):   # H,L,O,C уже зі знаком сторони (виходи), e = ціна входу зі знаком
    R=(e-sl)*st_mult;u,v=(H-e)/R,(L-e)/R;z=np.flatnonzero(v<=-1);z=z[0] if len(z) else 10**9;r=[]
    for T in TS: y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;r.append(T if y<z else(min(-1,(O[z]-e)/R) if z<10**9 else (C[-1]-e)/R))
    return r
for s in d.s.unique():
    z=np.load(f'sec/{s}_s15.npz');D=pd.DataFrame({c:z[c] for c in z.files if c!='t'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));D=D[~D.index.duplicated()].sort_index();D=D[D.index.dayofweek<5];ix=D.index.values
    for x in d[d.s==s].itertuples():
        g=x.sd;j=np.searchsorted(ix,np.datetime64(x.now));A=[D[c].values[j:j+57600]*g for c in(('bh','bl','bo','bc') if g>0 else('al','ah','ao','ac'))]
        for k in K: out.append(('груд',x.now,k,x.spr/k,*ev(*A,g,g*x.ent,g*x.sl,k)))
n=pd.read_pickle('nine.pkl');n=n[n.now<'2026-12-01']
from month import lm
from bask import m1,fl
for s in n.s.unique():
    b=lm(s) if s in('EURUSD','GBPUSD','XAUUSD') else fl(s) if s in('QQQ','SPY') else m1(s);b=b[(b.index.dayofweek<5)&(b.index>='2026-08-30')&(b.o>0)];te=(b.index+pd.Timedelta(minutes=1)).values
    for x in n[n.s==s].itertuples():
        g=x.sd;j=np.searchsorted(te,np.datetime64(x.now),side='right');h,l=(b.h.values,b.l.values) if g>0 else (b.l.values,b.h.values);e=b.o.values[j] if j<len(b) else np.nan
        if not g*(e-x.sl)>0: continue
        A=[a[j:j+14400]*g for a in(h,l,b.o.values,b.c.values)]
        for k in K: r=ev(*A,g,g*e,g*x.sl,k);out.append(('осінь',x.now,k,x.c/k,*[a-x.c/k for a in r]))
o=pd.DataFrame(out,columns=['p','now','k','c']+[f'T{t}' for t in TS]);o['d']=o.now.dt.date
for p in('груд','осінь'):
    print('\n##',p)
    for k in K:
        a=o[(o.p==p)&(o.k==k)];print(f"стоп ×{k}: n{len(a)} | "+' | '.join(f"ціль {t}R WR {(a[f'T{t}']>0).mean():.0%} PF {a[f'T{t}'][a[f'T{t}']>0].sum()/-a[f'T{t}'][a[f'T{t}']<0].sum():.2f} {a[f'T{t}'].mean():+.3f}" for t in TS))
