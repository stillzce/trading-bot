import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('year.pkl');Q=Q[Q.now>='2026-09-01'].copy();SS=list(Q.s.unique());IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD'];US=['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY','XAU','XAGUSD']
def one(s):
    d,_=get(s);d=d[d.index>='2026-08-01'];T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L,C,O=(d[k].values for k in'hlco');z=Q[Q.s==s];rg=np.random.default_rng(abs(hash(s))%999 if 0 else sum(map(ord,s)));a=int(np.searchsorted(d.index,pd.Timestamp('2026-09-01')));o=[]
    for rep in range(5):
        for x in z.itertuples():
            j=int(rg.integers(a,len(C)-20));sd=rg.choice([-1,1]);e=C[j-1];r=abs(x.e-x.sl)/x.e*e;b=int(np.searchsorted(T,T[j-1]+np.timedelta64(21,'D'),side='right'));u=((H[j:b]-e) if sd>0 else(e-L[j:b]))/r;v=((L[j:b]-e) if sd>0 else(e-H[j:b]))/r;st=np.flatnonzero(v<=-1);n=st[0] if len(st) else len(u);ls=min(-1,sd*(O[j+n]-e)/r) if len(st) else sd*(C[min(b,len(C))-1]-e)/r;w=np.flatnonzero(u>=1);w3=np.flatnonzero(u>=3)
            o.append((rep,s,x.f,T[j-1],sd,x.cs,u[:n].max() if n else 0,T[j+n] if len(st) else np.datetime64('2030-01-01'),1. if len(w) and w[0]<n else ls,3. if len(w3) and w3[0]<n else ls))
    return pd.DataFrame(o,columns='rep s f now sd cs pk out t1 t3'.split())
def pos(z):
    k=[]
    for _,g in z.sort_values('now').groupby(['s','sd']):
        free=pd.Timestamp('2025-01-01')
        for x in g.itertuples():
            if x.now<free: continue
            free=min(pd.Timestamp(x.out),x.now+pd.Timedelta('48h'));k.append(x.Index)
    return z.loc[k].sort_values('now')
PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9)
def rep(n,z):
    c=np.where(z.pk>=1,.95*z.pk,-1.)-z.cs;c=pd.Series(c);r1=z.t1-z.cs;r3=z.t3-z.cs;print(f'{n}: угод {len(z)} вр {(z.pk>=1).mean():.1%} сер.стеля {c.mean():+.2f} PF {PF(c):.2f} R {c.sum():+.0f} макс {.95*z.pk.max():.0f} $1000→{1000*np.prod(1+.01*c):,.0f} | 1R PF {PF(r1):.2f} ${1000*np.prod(1+.01*r1):,.0f} 3R PF {PF(r3):.2f} ${1000*np.prod(1+.01*r3):,.0f}')
if __name__=='__main__':
    with Pool(2) as p: c=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    a=pos(Q);rep('СЕТАПИ вер-груд',a)
    for i in range(5): rep(f'МОНЕТКА {i+1}',pos(c[c.rep==i]))
    rg=np.random.default_rng(1);xs=[];ys=[]
    f=lambda z:1000*np.prod(1+.01*(np.where(z.pk>=1,.95*z.pk,-1.)-z.cs))
    cc=[pos(c[c.rep==i]) for i in range(5)]
    for _ in range(1000): xs.append(f(a.sample(400,random_state=int(rg.integers(1e9)))));ys.append(f(cc[_%5].sample(400,random_state=int(rg.integers(1e9)))))
    print('по 400 угод: сетапи медіана',f'{np.median(xs):,.0f}','монетка',f'{np.median(ys):,.0f}')
    # відносна сила
    R={};idx=pd.date_range('2026-08-20','2026-12-22',freq='5min')
    for s in SS:
        d,_=get(s);d=d[d.index>='2026-07-01'];cl=d.c.copy();cl.index=cl.index+pd.Timedelta('5min');at=(d.h.resample('1D').max()-d.l.resample('1D').min()).dropna().rolling(14).mean().shift(1);at.index=at.index;A=at.reindex(idx.normalize(),method='ffill').values;g=1 if s!='USDJPY' else -1
        for h,n in((1,12),(4,48),(24,288),(120,1440)): R[s,h]=pd.Series(g*(cl.diff(n)).reindex(idx,method='ffill').values/A,idx)
    F=[]
    for x in Q.itertuples():
        G=IX if x.s in IX else US if x.s in US else None;o=[]
        for h in(1,4,24,120):
            if G is None or x.now not in idx: o+=[np.nan]*2;continue
            v=np.array([R[s,h].get(x.now,np.nan) for s in G]);m=R[x.s,h].get(x.now,np.nan);sg=x.sd*(-1 if x.s=='USDJPY' else 1);ot=np.array([v[i] for i,s in enumerate(G) if s!=x.s]);o+=[np.nanmean((sg*ot)<(sg*m)),sg*(m-np.nanmedian(ot))]
        F.append(o)
    F=pd.DataFrame(F,index=Q.index,columns=[f'{a}_{h}' for h in(1,4,24,120) for a in('rank','diff')]);Q=Q.join(F);Q['y']=Q.pk>=1;Q['w']=Q.now.dt.strftime('%m%d')
    Q.to_pickle('rs.pkl');b=Q[Q.rank_4.notna()];print('\nвідносна сила: база',round(b.y.mean(),3),len(b))
    for h in(1,4,24,120):
        for n,k in(('найсильніший у наш бік (верх 25%)',b[f'rank_{h}']>=.75),('найслабший (низ 25%)',b[f'rank_{h}']<=.25)):
            z=b[k];m=[f'{v.y.mean():.0%}' for _,v in z.groupby(z.now.dt.month)];x=(z.y-b.y.mean()).groupby(z.w).sum();print(f'{h:4d} год {n:34s} n={len(z)} {z.y.mean():.1%} міс {m} t {x.sum()/np.sqrt((x**2).sum()):+.1f}  ',end='');rep('',pos(z))
