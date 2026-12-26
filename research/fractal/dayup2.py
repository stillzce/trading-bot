# research only: ті самі правила «Фрактала», але на старших ТФ (H4..D, дно до W), проти випадкових входів у той самий бік і час
import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('htf.pkl');SS=list(Q.s.unique());EN=[240,480,720,1440]
def one(s):
    d,co=get(s);B={m:X.res(d,m) for m in EN};B[10080]=d.resample('W-MON',closed='left',label='left').agg(X.AG).dropna()
    r=X.signals(B,EN);h=X.res(d,60);T=(h.index+pd.Timedelta('1h')).values.astype('datetime64[ns]');O,H,L,C=(h[k].values for k in'ohlc');AT=pd.Series((H-L)/C).rolling(240,min_periods=50).mean().values;rng=np.random.default_rng(7);last=T[-1]
    r=r[(r.blk==0)].sort_values('now');rev={sd:np.unique(r[r.sd==-sd].now.values.astype('datetime64[ns]')) for sd in(1,-1)};o=[]
    def sim(j,e,R,sd,f,cs,rv=None):
        n=min(j+f//60*60,len(C));
        if n-j<20: return None
        u=((H[j:n]-e) if sd>0 else(e-L[j:n]))/R;v=((L[j:n]-e) if sd>0 else(e-H[j:n]))/R;c=sd*(C[j:n]-e)/R;op=sd*(O[j:n]-e)/R;I=10**9
        fi=lambda m:(lambda z:z[0] if len(z) else I)(np.flatnonzero(m));st=fi(v<=-1);ls=min(-1,op[st]) if st<I else 0;sw=(1e-1 if s in('BTCUSD','ETHUSD') else 5e-2)/365*e/R/24*1.4;res=[]
        for k in(1,3,5): t=fi(u>=k);res.append((k-sw*t if t<st else ls-sw*st if st<I else c[-1]-sw*len(c))-cs)
        res.append(float(fi(u>=1)<st))
        if rv is not None: ix=min(rv-j,len(c)-1);ix=max(ix,0);res.append((ls-sw*st if st<=ix else c[ix]-sw*ix)-cs)
        else: res.append(np.nan)
        res.append(u[:min(st,len(u))].max() if st>0 else 0);return res
    for x in r.itertuples():
        t=np.datetime64(x.now);j=np.searchsorted(T,t,side='right');R=abs(x.e-x.sl)
        if j>=len(T)-20 or R<=0: continue
        A=rev[x.sd];a=np.searchsorted(A,t,side='right');rv=np.searchsorted(T,A[a],side='right') if a<len(A) else len(T)
        z=sim(j,x.e,R,x.sd,x.f,co*x.e/R,rv)
        if z is None: continue
        a0,a1=max(j-3000,1),min(j+3000,len(C)-x.f//60*60)   # ±півроку
        K=[]
        if a1>a0+100:
            for jj in rng.integers(a0,a1,40):
                e=C[jj-1];rr=R/x.e*e*AT[jj-1]/AT[j-1];y=sim(jj,e,rr,x.sd,x.f,co*e/rr) if rr>0 else None
                if y: K.append(y)
        k=np.nanmean(np.array(K),0) if K else [np.nan]*6
        o.append((s,x.f,x.now,x.sd,x.base,co*x.e/R,x.k if 'k' in r else 0,*z,*k))
    return pd.DataFrame(o,columns='s f now sd base cs k g1 g3 g5 hit rev peak k1 k3 k5 khit krev kpeak'.split())
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    q.to_pickle('dayup2.pkl')
    CR=['BTCUSD','ETHUSD'];IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD'];FX=['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY'];CM=['XAU','XAGUSD','OIL','BRENTCMDUSD','COPPERCMDUSD']
    def row(t,y):
        if len(y)<15: print(f'{t:26s} n={len(y)}');return
        w=y.assign(w=y.now.dt.strftime('%Y%W'));df=(w.g3-w.k3);cl=df.groupby(w.w).sum();tt=cl.sum()/np.sqrt((cl**2).sum())
        print(f'{t:26s} n={len(y):5d} 1R {y.hit.mean():.0%} (вип {y.khit.mean():.0%}) | 1R-ціль {y.g1.mean():+.2f} ({y.k1.mean():+.2f}) | 3R {y.g3.mean():+.2f} ({y.k3.mean():+.2f}) t{tt:+.1f} | 5R {y.g5.mean():+.2f} ({y.k5.mean():+.2f}) | реверс {y.rev.mean():+.2f} | ≥5R {(y.peak>=5).mean():.0%} ≥10R {(y.peak>=10).mean():.0%}')
    row('усе H4+',q)
    for f in EN: row(f'вхід {f//60}г',q[q.f==f])
    row('вхід H8+',q[q.f>=480])
    for b in(240,480,720,1440,10080): row(f'база {b//60}г',q[q.base==b])
    for n,g in(('крипта',CR),('індекси',IX),('форекс',FX),('сировина',CM)):
        for sd in(1,-1): row(f'{n} {"лонг" if sd>0 else "шорт"}',q[q.s.isin(g)&(q.sd==sd)])
    for sd in(1,-1): row('D вхід '+('лонг' if sd>0 else 'шорт'),q[(q.f==1440)&(q.sd==sd)])
    for a,b in((2004,2018),(2019,2022),(2023,2026)): row(f'{a}-{b}',q[q.now.dt.year.between(a,b)]);row(f'  H8+ {a}-{b}',q[q.now.dt.year.between(a,b)&(q.f>=480)])
    for y in(1,): 
        for s,z in q.groupby('s'): row(s,z)
