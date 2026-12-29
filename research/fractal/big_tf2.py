import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings,os;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
TF=[60,120,240,360,480,720,1440,2880,4320,10080];SS=sorted(pd.read_pickle('nctx.pkl').s.unique())
def rs(d,m):
    if m<=1440: return X.res(d,m)
    k=d.index.normalize();k=k-pd.to_timedelta(k.dayofweek,unit='D') if m==10080 else pd.DatetimeIndex(pd.Timestamp('2000-01-03')+pd.to_timedelta(((k-pd.Timestamp('2000-01-03')).days//(m//1440))*(m//1440),unit='D'))
    return d.groupby(k).agg(X.AG)
def walk(h,l,t,j,e,R,sd,H=9000):
    hh,ll=h[j:j+H],l[j:j+H];up,dn=((hh-e)/R,(ll-e)/R) if sd>0 else ((e-ll)/R,(e-hh)/R)
    s=np.flatnonzero(dn<=-1);op=not len(s);s=s[0] if len(s) else len(up);o={'pk':max(up[:s].max(),0) if s else 0.,'open':op}
    for G in(1,2,3,5,10):
        w=np.flatnonzero(up[:s]>=G);k=w[0] if len(w) else min(s,len(up)-1);o[f'r{G}']=G if len(w) else (-1. if not op else (up[-1]+dn[-1])/2);o[f'd{G}']=(t[min(j+k,len(t)-1)]-t[j])/np.timedelta64(1,'D')
    return o
def one(s):
    d,c=get(s);d=d[~d.index.duplicated()].sort_index()[list('ohlc')];B={m:rs(d,m) for m in TF};B={m:b for m,b in B.items() if len(b)>=100};X.STD=set(B)
    r=X.signals(B,sorted(B));r=r[(r.blk==0)&~r.sweep.astype(bool)].sort_values(['now','f'],ascending=[True,False]);b=B[60];h,l,cl=b.h.values,b.l.values,b.c.values;t=b.index.values;te=t+np.timedelta64(60,'m');dc=B[1440].c;dt=B[1440].index.values+np.timedelta64(1440,'m')
    rng=np.random.default_rng(len(d)%2**32);at=pd.Series((h-l)/cl).rolling(480,min_periods=200).mean().values;La={1:[],-1:[]};out=[];C=float(np.atleast_1d(c)[0]) if not isinstance(c,dict) else 1e-4
    for x in r.itertuples():
        n=np.datetime64(x.now);R=abs(x.e-x.sl);j=int(np.searchsorted(te,n,side='right'))
        if j>=len(t)-50 or R<=0: continue
        a=La[x.sd];
        if any(abs(z-x.sl)<.25*R and n-q<np.timedelta64(max(48,x.f*30//60),'h') for z,q in a[-30:]): continue
        a.append((x.sl,n));i=int(np.searchsorted(dt,n,side='right'))-1;m=lambda k:x.sd*np.log(dc.values[i]/dc.values[i-k]) if i>=k else np.nan
        o=dict(s=s,f=x.f,base=x.base,now=x.now,sd=x.sd,Rp=R/x.e,ctl=0,m20=m(20),m60=m(60),m250=m(250),**walk(h,l,t,j,x.e,R,x.sd));out.append(o)
        for _ in range(8):                       # випадковий вхід: той самий ринок, бік, розмір стопа, ±120 днів
            jj=int(rng.integers(600,len(t)-50));rp=R/x.e/at[j-1]*at[jj-1]
            if 1e-5<rp<.9: e=cl[jj-1];out.append(dict(s=s,f=x.f,base=x.base,now=pd.Timestamp(te[jj-1]),sd=x.sd,Rp=rp,ctl=1,**walk(h,l,t,jj,e,rp*e,x.sd)))
    print(s,C,sum(not o['ctl'] for o in out),flush=True);return pd.DataFrame(out)
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    q.to_pickle('big_tf2.pkl');q['tr']=q.now<'2020-01-01';q['mo']=q.s+q.now.dt.to_period('M').astype(str)
    sp=1.5e-4;sw=.03/365
    for G in(1,2,3,5,10): q[f'n{G}']=q[f'r{G}']-(sp+sw*q[f'd{G}'])/q.Rp
    def T(a,b,c):
        z=pd.concat([(a[c]-a[c].mean()).groupby(a.now.dt.to_period('M')).sum()/len(a),-(b[c]-b[c].mean()).groupby(b.now.dt.to_period('M')).sum()/len(b)]).groupby(level=0).sum();v=a[c].mean()-b[c].mean();return v,v/np.sqrt((z**2).sum())
    def rep(n,z):
        s=f'{n:12s}'
        for tr in(True,False):
            A,B=z[(z.tr==tr)&(z.ctl==0)],z[(z.tr==tr)&(z.ctl==1)]
            if len(A)<25: continue
            s+=f" | {'08–19' if tr else '20–26'} n{len(A)} ≥1R {(A.pk>=1).mean():.0%}/{(B.pk>=1).mean():.0%} ≥5R {(A.pk>=5).mean():.1%}/{(B.pk>=5).mean():.1%} 3R {A.n3.mean():+.2f}/{B.n3.mean():+.2f} 5R {A.n5.mean():+.2f}/{B.n5.mean():+.2f} різн5 {T(A,B,'n5')[0]:+.2f} t{T(A,B,'n5')[1]:.1f}"
        print(s)
    print('сетап / випадковий вхід, зі спредом і свопом')
    for m in TF: rep(X.name(m) if m<1440 else {1440:'D1',2880:'2D',4320:'3D',10080:'W'}[m],q[q.f==m])
    rep('H4–H12',q[q.f.between(240,720)]);rep('D1+',q[q.f>=1440]);rep('база D1+',q[q.base>=1440]);rep('D1+ лонг',q[(q.f>=1440)&(q.sd>0)]);rep('D1+ шорт',q[(q.f>=1440)&(q.sd<0)])
