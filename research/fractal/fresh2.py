import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from big_tf import rs
Z={k:v for k,v in np.load('daily.npz').items()};NM=list(Z['n']);GR=list(Z['g']);TF=[1440,2880,4320,10080];SP={'акції США':5e-4,'фонди':5e-4,'валютні кроси':3e-4,'товари':6e-4,'крипта':2e-3}
def walk(h,l,o_,c,t,j,e,R,sd,H=500):
    hh,ll,oo=h[j:j+H],l[j:j+H],o_[j:j+H];up,dn,op_=((hh-e)/R,(ll-e)/R,(oo-e)/R) if sd>0 else ((e-ll)/R,(e-hh)/R,(e-oo)/R)
    s=np.flatnonzero(dn<=-1);op=not len(s);s=s[0] if len(s) else len(up);loss=min(-1.,op_[s]) if not op else 0;end=sd*(c[min(j+H,len(c))-1]-e)/R;o={'pk':max(up[:s].max(),0) if s else 0.,'open':op}
    for G in(1,3,5,10): w=np.flatnonzero(up[:s]>=G);k=w[0] if len(w) else min(s,len(up)-1);o[f'r{G}']=G if len(w) else (end if op else loss);o[f'd{G}']=t[min(j+k,len(t)-1)]-t[j]+1
    return o
def one(k):
    m=Z['i']==k;d=pd.DataFrame({c:Z[c][m].astype(float) for c in'ohlc'},index=pd.to_datetime(Z['t'][m].astype('int64'),unit='D'));d=d[~d.index.duplicated()].sort_index();d=d[(d>0).all(axis=1)&(d.index.dayofweek<5)]
    d['h']=d[list('ohlc')].max(axis=1);d['l']=d[list('ohlc')].min(axis=1);jump=d.c.pct_change().abs()>.6
    B={m:(d if m==1440 else rs(d,m)) for m in TF};B={m:b for m,b in B.items() if len(b)>=100};X.STD=set(B)
    r=X.signals(B,sorted(B));r=r[(r.blk==0)&~r.sweep.astype(bool)].sort_values(['now','f'],ascending=[True,False]);o_,h,l,c=(d[x].values for x in'ohlc');te=d.index.values+np.timedelta64(1,'D');t=(te.astype('datetime64[D]').astype(int));rng=np.random.default_rng(k);atr=pd.Series(np.maximum(h-l,np.abs(h-np.r_[c[0],c[:-1]]))/c).rolling(20,min_periods=15).mean().values;La={1:[],-1:[]};out=[]
    for x in r.itertuples():
        n=np.datetime64(x.now);j=int(np.searchsorted(te,n,side='right'));R=abs(x.e-x.sl);a=La[x.sd]
        if j>=len(c)-20 or R/x.e<1e-3 or R/x.e>.8: continue
        if any(abs(z-x.sl)<.25*R and n-q<np.timedelta64(x.f*30//60,'h') for z,q in a[-30:]): continue
        a.append((x.sl,n));b=dict(g=GR[k],s=NM[k],f=x.f,sd=x.sd);out.append(dict(**b,Rp=R/x.e,now=x.now,ctl=0,**walk(h,l,o_,c,t,j,x.e,R,x.sd)))
        for _ in range(6):
            jj=int(rng.integers(40,len(c)-20));rp=R/x.e/atr[j-1]*atr[jj-1]
            if 1e-3<rp<.8: out.append(dict(**b,Rp=rp,now=pd.Timestamp(te[jj-1]),ctl=1,**walk(h,l,o_,c,t,jj,c[jj-1],rp*c[jj-1],x.sd)))
    return pd.DataFrame(out)
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,range(len(NM)),chunksize=4),ignore_index=True)
    q.to_pickle('fresh2.pkl');sp=q.g.map(SP)
    for G in(1,3,5,10): q[f'n{G}']=q[f'r{G}']-(sp+.03/365*q[f'd{G}'])/q.Rp
    def T(a,b,c):
        w=lambda z,s:s*(z[c]-z[c].mean()).groupby(z.now.dt.to_period('Q')).sum()/len(z);z=pd.concat([w(a,1),w(b,-1)]).groupby(level=0).sum();v=a[c].mean()-b[c].mean();return v,v/np.sqrt((z**2).sum())
    def rep(n,z):
        A,B=z[z.ctl==0],z[z.ctl==1]
        if len(A)<30: return
        print(f'{n:26s} n{len(A):5d} ≥1R {(A.pk>=1).mean():.1%}/{(B.pk>=1).mean():.1%} ≥5R {(A.pk>=5).mean():.1%}/{(B.pk>=5).mean():.1%} 1R {A.n1.mean():+.3f}/{B.n1.mean():+.3f} 3R {A.n3.mean():+.3f}/{B.n3.mean():+.3f} 5R {A.n5.mean():+.3f}/{B.n5.mean():+.3f} різн5 {T(A,B,"n5")[0]:+.3f} t{T(A,B,"n5")[1]:.1f}')
    print('НОВІ РИНКИ: сетап / випадковий вхід (спред, своп, геп через стоп)');rep('усі D1+',q);rep('лонг',q[q.sd>0]);rep('шорт',q[q.sd<0])
    for f,n in zip(TF,('D1','2D','3D','W')): rep(n,q[q.f==f]);rep(n+' лонг',q[(q.f==f)&(q.sd>0)])
    for g,x in q.groupby('g'): rep(g,x);rep(g+' лонг',x[x.sd>0]);rep(g+' шорт',x[x.sd<0])
    y=q.now.dt.year
    for a,b in((1990,1999),(2000,2009),(2010,2019),(2020,2026)): rep(f'{a}–{b}',q[y.between(a,b)]);rep(f'{a}–{b} лонг',q[y.between(a,b)&(q.sd>0)])
