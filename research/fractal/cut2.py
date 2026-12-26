import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as H
from multiprocessing import Pool
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True)
IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD']
# своп: ~2 доби утримання в середньому для цілі 3R пропорційно R/ATR (грубо, консервативно 1 доба)
q['rp']=(q.e-q.sl).abs()/q.e;q['sw']=1.4e-4*1.4/q.rp*np.where(q.f>=30,1.5,.7);q['n']=q.g3-q.cs-q.sw;q['d']=q.now.dt.strftime('%y%m%d');q['yr']=q.now.dt.year
Z=q.drop(columns=['s','e','sl','r1','r3','r5','peak','g3','g5','g10','n','d','now','yr','sw','rp']).apply(pd.to_numeric,errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan);Z['ix']=q.s.isin(IX)*1.
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
Zv=Z.values.astype(np.float32);cols=list(Z.columns)
def run(a):
    seed,mode=a;rng=np.random.default_rng(seed);y=q.n.values.copy();use=np.ones(len(cols),bool)
    if mode=='placebo':   # перемішати результати між днями всередині року й квантилів спреду -> зв'язок з ознаками зникає, вартість лишається
        g=q.g3.values.copy();cb=pd.qcut(q.cs,10,labels=False).values
        for yy in q.yr.unique():
            for b in range(10): i=np.flatnonzero((q.yr.values==yy)&(cb==b));g[i]=g[rng.permutation(i)]
        y=g-q.cs.values-q.sw.values
    if mode=='nocost': use[[cols.index(c) for c in('cs',)]]=False
    P=np.full(len(q),np.nan);TH={c:np.full(len(q),np.inf) for c in(.9,.95,.98)};now=q.now.values
    for yr in range(2016,2027):
        lim=np.datetime64(f'{yr}-01-01')-np.timedelta64(14,'D');tr=np.flatnonzero(now<lim);te=np.flatnonzero(q.yr.values==yr)
        mk=lambda:H(max_iter=150,learning_rate=.03,max_leaf_nodes=10,min_samples_leaf=600,l2_regularization=30,max_features=.5,random_state=seed)
        # поріг: з моделі без останнього року на останньому році (тільки минуле)
        l2=np.datetime64(f'{yr-1}-01-01')-np.timedelta64(14,'D');t0=tr[now[tr]<l2];v0=tr[now[tr]>=np.datetime64(f'{yr-1}-01-01')]
        pv=mk().fit(Zv[t0][:,use],y[t0]).predict(Zv[v0][:,use]);P[te]=mk().fit(Zv[tr][:,use],y[tr]).predict(Zv[te][:,use])
        for c in TH: TH[c][te]=np.quantile(pv,c)
    return a,P,TH,y
if __name__=='__main__':
    import time;t0=time.time();H(max_iter=150,learning_rate=.03,max_leaf_nodes=10,min_samples_leaf=600,max_features=.5).fit(Zv[:80000],q.n[:80000]);print('один фіт',round(time.time()-t0,1),flush=True)
    J=[(s,'real') for s in range(5)]+[(s,'placebo') for s in range(8)]
    with Pool(2) as p:
        R=[]
        for r in p.imap(run,J):
            R.append(r);pd.to_pickle(R,'cut2R.pkl');print('ready',r[0],flush=True)
    out={}
    for (s,m),P,TH,y in R:
        o=[]
        for c in(.9,.95,.98):
            k=P>TH[c];v=y[k];w=k&(q.yr.values>=2023);o.append(f'{c:.0%}: n={k.sum():5d} {v.mean():+.3f} [23-26 n={w.sum()} {y[w].mean():+.3f}]')
        print(m,s,' | '.join(o))
    real=[r for r in R if r[0][1]=='real'];P=np.mean([r[1] for r in real],0);T={c:np.mean([r[2][c] for r in real],0) for c in(.9,.95,.98)}
    print('\nСЕРЕДНЄ 8 МОДЕЛЕЙ, поріг лише з минулого, нетто зі свопом')
    for c in T:
        k=P>T[c];v=q[k];print(f'{c:.0%} n={len(v)} 1R {(v.r1>0).mean():.1%} брутто {v.g3.mean():+.3f} нетто {v.n.mean():+.3f} t{tt(v.n,v.d):+.1f} ≥5R {(v.peak>=5).mean():.1%} ≥10R {(v.peak>=10).mean():.1%}')
        print(v.groupby('yr').n.agg(['size','mean']).round(2).T.to_string())
        u=v[~((v.groupby(['s','sd']).now.diff())<pd.Timedelta('12h'))];print('  без повторів одного руху n',len(u),'нетто',round(u.n.mean(),3),'t',round(tt(u.n,u.d),1),'23-26',round(u.n[u.yr>=2023].mean(),3),(u.yr>=2023).sum())
        if c>=.95:
            print('  ринки',v.groupby('s').n.agg(['size','mean']).round(2).T.to_string());print('  бік',v.groupby('sd').n.agg(['size','mean']).round(2).T.to_dict(),'ТФ',v.groupby('f').n.agg(['size','mean']).round(2).T.to_dict())
            rest=q[(q.yr>=2016)&~k];ds=[(a,(v[a].astype(float).mean()-rest[a].astype(float).mean())/(rest[a].astype(float).std()+1e-9)) for a in cols if a!='ix' and v[a].notna().any()];ds=sorted(ds,key=lambda x:-abs(x[1]))[:14];print('  чим відрізняються:',[(a,round(b,2),'%.2f проти %.2f'%(v[a].astype(float).mean(),rest[a].astype(float).mean())) for a,b in ds])
    pd.to_pickle(dict(P=P,T=T),'cut2.pkl')
