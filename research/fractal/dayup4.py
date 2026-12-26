# research only: ті самі правила «Фрактала», але на старших ТФ (H4..D, дно до W), проти випадкових входів у той самий бік і час
import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('htf.pkl');SS=list(Q.s.unique());EN=[60,120,240,480,720,1440]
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
IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD']
def sma(s):
    d,_=get(s);c=d.c.resample('1D').last().dropna();m=c.rolling(200).mean();x=(c>m).astype(float).where(m.notna());x.index=x.index+pd.Timedelta('1D');return x
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True);M=dict(zip(SS,p.map(sma,SS)))
    q=q.sort_values('now');q['up']=np.nan
    for s,z in q.groupby('s'): q.loc[z.index,'up']=M[s].reindex(z.now,method='ffill').values
    q.to_pickle('dayup4.pkl')
    def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
    def row(t,y):
        if len(y)<20: print(t,len(y));return
        w=y.now.dt.strftime('%Y%W');e=y.g3.cumsum();print(f'{t:36s} n={len(y):5d} 1R {y.hit.mean():.0%}/{y.khit.mean():.0%} | 3R {y.g3.mean():+.2f} монетка {y.k3.mean():+.2f} | t0 {tt(y.g3,w):+.1f} tм {tt(y.g3-y.k3,w):+.1f} | PF {y.g3[y.g3>0].sum()/-y.g3[y.g3<0].sum():.2f} | реверс {y.rev.mean():+.2f} | просадка {(e.cummax()-e).max():.0f}R')
    G={'індекси':q.s.isin(IX),'золото,срібло':q.s.isin(['XAU','XAGUSD']),'крипта':q.s.isin(['BTCUSD','ETHUSD']),'форекс':q.s.isin(['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY']),'нафта,мідь':q.s.isin(['OIL','BRENTCMDUSD','COPPERCMDUSD'])}
    for n,g in G.items():
        for sd in(1,-1):
            nm=n+(' лонг' if sd>0 else ' шорт');k=g&(q.sd==sd);row(nm,q[k]);row(nm+' ЗА трендом',q[k&(q.up==(sd>0))]);row(nm+' проти тренду',q[k&(q.up==(sd<0))])
    k=G['індекси']&(q.sd>0)&(q.up==1)
    for f in EN: row(f'  індекси лонг+тренд вхід H{f//60}',q[k&(q.f==f)])
    for a,b in((2008,2016),(2017,2020),(2021,2023),(2024,2026)): row(f'  індекси лонг+тренд {a}-{b}',q[k&q.now.dt.year.between(a,b)])
    z=q[k];print(z.groupby(z.now.dt.year).agg(n=('g3','size'),g=('g3','mean')).round(2).T.to_string());print(z.groupby('s').agg(n=('g3','size'),g=('g3','mean'),k=('k3','mean')).round(2).T.to_string())
    a=q[q.up==(q.sd>0)];row('усі 23 ЗА трендом',a);row('усі 23 проти',q[q.up==(q.sd<0)])
