import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('nctx.pkl');Q=Q[Q.bars_from_low.notna()];U=Q[(Q.leg_day>=1)].copy();SS=list(Q.s.unique());I=10**9;m5=np.timedelta64(5,'m')
def one(s):
    d,co=get(s);T=d.index.values.astype('datetime64[ns]')+m5;O,H,L,C=(d[k].values for k in'ohlc');q=U[U.s==s].copy();fi=lambda m:(lambda z:int(z[0]) if len(z) else I)(np.flatnonzero(m));R=[];rg=np.random.default_rng(3)
    def sim(j,e,r,sd):
        j1=min(j+2880*2,len(C));   # до ~20 торгових днів
        if j1-j<50: return [np.nan]*7
        u=((H[j:j1]-e) if sd>0 else(e-L[j:j1]))/r;v=((L[j:j1]-e) if sd>0 else(e-H[j:j1]))/r;st=fi(v<=-1);op=sd*(O[j:j1]-e)/r;dd=(T[j:j1]-T[j])/np.timedelta64(1,'D');sw=(1e-1 if s in('BTCUSD','ETHUSD') else 5e-2)/365*e/r;o=[]
        for t in(1,2,3,5): w=fi(u>=t);x=min(w,st,len(u)-1);o.append((t if w<st else min(-1,op[st]) if st<I else sd*(C[j1-1]-e)/r)-sw*dd[x]);h=dd[x]
        o.append(float(fi(u>=1)<st));o.append(u[:min(st,len(u))].max() if st>0 else 0);w=min(fi(u>=3),st,len(u)-1);o.append(dd[w]);return o
    for x in q.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));r=abs(x.e-x.sl);a=sim(j,x.e,r,x.sd);b=[]
        for jj in j+rg.integers(-72,289,6):   # випадковий момент поруч: від -6 до +24 год, той самий бік і стоп
            if 1<jj<len(C)-60: b.append(sim(jj,C[jj-1],r,x.sd))
        R.append(a+list(np.nanmean(np.array(b),0)[:5]) if b else a+[np.nan]*5)
    q[['p1','p2','p3','p5','h1','pk','hold','k1','k2','k3','k5','kh']]=R;return q
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1))
    q=q[q.p3.notna()].sort_values('now');q['yr']=q.now.dt.year;q['w']=q.now.dt.strftime('%G%V');q.to_pickle('panic.pkl')
    def row(t,k,cm=2,full=False):
        z=q[k];
        if len(z)<40: print(t,len(z));return
        n=z.p3-cm*z.cs;P=[z.yr<2016,z.yr.between(2016,2019),z.yr.between(2020,2022),z.yr>=2023];print(f'{t:44s} n={len(z):5d} 1R {z.h1.mean():.0%}/вип {z.kh.mean():.0%} | нетто 1R {(z.p1-cm*z.cs).mean():+.2f} 2R {(z.p2-cm*z.cs).mean():+.2f} 3R {n.mean():+.3f} (t тиж {tt(n,z.w):+.1f}) 5R {(z.p5-cm*z.cs).mean():+.2f} | вип 3R {(z.k3-cm*z.cs).mean():+.2f} | періоди',[(int(p.sum()),round(n[p].mean(),2)) for p in P],f'трим {z.hold.median():.1f} дн')
    sw=q.sweep_day.astype(bool)
    for a in(1,1.25,1.5,1.75,2,2.5): row(f'пролив >= {a} ден. ходу',q.leg_day>=a);row(f'   + знято вчорашній край',(q.leg_day>=a)&sw)
    for st in(.2,.3,.4,.5,.7): row(f'пролив>=1.5 + стоп >= {st} ден. ходу',(q.leg_day>=1.5)&(q.stop_atr>=st));row(f'   + знято вчорашній',(q.leg_day>=1.5)&(q.stop_atr>=st)&sw)
    for v in(1,1.3,1.6,2): row(f'пролив>=1.5 + волатильність 4г >= {v}',(q.leg_day>=1.5)&(q.vol4h>=v))
    b=(q.leg_day>=1.5)&(q.stop_atr>=.4);row('БАЗА: пролив>=1.5, стоп>=0.4',b);row('  лонг',b&(q.sd>0));row('  шорт',b&(q.sd<0))
    G={'індекси':['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD'],'форекс':['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY'],'крипта':['BTCUSD','ETHUSD'],'сировина':['XAU','XAGUSD','OIL','BRENTCMDUSD','COPPERCMDUSD']}
    for n,g in G.items():
        for sd in(1,-1): row(f'  {n} {"лонг" if sd>0 else "шорт"}',b&q.s.isin(g)&(q.sd==sd))
    z=q[b].copy();z['n']=z.p3-2*z.cs;u=z[~(z.groupby(['s','sd']).now.diff()<pd.Timedelta('24h'))];print('без повторів одного руху: n',len(u),'нетто',round(u.n.mean(),3),'t',round(tt(u.n,u.w),1),'з 2023',round(u.n[u.yr>=2023].mean(),3),(u.yr>=2023).sum())
    print(u.groupby('yr').n.agg(['size','mean']).round(2).T.to_string());g=u.groupby('s').n.agg(['size','mean']).round(2);print(g.T.to_string());print('плюс',(g['mean']>0).sum(),'з',len(g))
    e=u.n.cumsum();print('PF',round(u.n[u.n>0].sum()/-u.n[u.n<0].sum(),2),'просадка R',round((e.cummax()-e).max(),1),'сума',round(e.iloc[-1],1),'вінрейт 3R',round((u.n>0).mean(),3),'серія',int((u.n<=0).astype(int).groupby((u.n>0).cumsum()).sum().max()))
    r=pd.read_pickle('cut2.pkl')
