import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Z=pd.read_pickle('pick2.pkl');A=pd.read_pickle('htf.pkl');SS=list(Z.s.unique());I=10**9;m5=np.timedelta64(5,'m')
def one(s):
    d,co=get(s);T=d.index.values.astype('datetime64[ns]')+m5;O,H,L,C=(d[k].values for k in'ohlc');h=A[A.s==s];ops={(F,sd):np.unique(h[(h.sd==-sd)&(h.f>=F)].now.values.astype('datetime64[ns]')) for F in(5,15,30,60) for sd in(1,-1)}
    roll={(k,sd):(pd.Series(L if sd>0 else -H).rolling(k).min().shift(1).values) for k in(12,48,288,864) for sd in(1,-1)};fi=lambda m:(lambda z:int(z[0]) if len(z) else I)(np.flatnonzero(m));R=[]
    for x in Z[Z.s==s].itertuples():
        sd=x.sd;e=sd*x.e;r=e-sd*x.sl;j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));j1=min(j+288*60,len(C))
        if j1-j<300: continue
        hi=(H if sd>0 else -L)[j:j1];lo=(L if sd>0 else -H)[j:j1];u=(hi-e)/r;v=(lo-e)/r;c=(sd*C[j:j1]-e)/r;op=(sd*O[j:j1]-e)/r;dd=(T[j:j1]-T[j])/np.timedelta64(1,'D');sw=(.1 if s in('BTCUSD','ETHUSD') else .05)/365*x.e/r;n=len(u);cs=x.cs
        st0=fi(v<=-1);one_=fi(u>=1);mx=np.maximum.accumulate(np.r_[-9,u[:-1]])  # пік до поточної свічки
        def run(stop,tg=None,ex=None):   # stop: масив рівнів у R, відомих до свічки
            k=fi(v<=stop);w=fi(u>=tg) if tg else I;q=ex if ex is not None else I;q=min(q,n-1)
            if w<k and w<=q: return tg-sw*dd[w],w
            if k<=q: return min(stop[k],op[k])-sw*dd[k],k
            return c[q]-sw*dd[q],q
        b=np.full(n,-1.);be=np.where(np.arange(n)>one_,0.,-1.);o={}
        for t in(1,2,3,5,10): o[f'ціль {t}R']=run(b,t)
        for t in(3,5,10): o[f'БУ після 1R, ціль {t}R']=run(be,t)
        for k in(1,2,3): tr=np.where(mx>=1,np.maximum(mx-k,-1),-1);o[f'трейл на {k}R від піка']=run(tr)
        for g in(.3,.5): o[f'віддаємо {g:.0%} піка після 2R']=run(np.where(mx>=2,mx*(1-g),-1.))
        o['замок +1R після 2R, далі без цілі до 10R']=run(np.where(mx>=2,1.,-1.),10);o['замок +1R після 3R, ціль 10R']=run(np.where(mx>=3,1.,-1.),10)
        for k,nm in((12,'1 год'),(48,'4 год'),(288,'1 день'),(864,'3 дні')):
            rl=(roll[k,sd][j:j1]-e)/r;o[f'після 1R стоп під мін. за {nm}']=run(np.maximum.accumulate(np.where((np.arange(n)>one_)&np.isfinite(rl),np.maximum(rl,-1),-1)))
        for F in(5,15,30,60):
            a=ops[F,sd];
            for nm,t0 in(('',np.datetime64(x.now)),(' лише після 1R',T[j+one_] if one_<n else None)):
                if t0 is None: ex=n-1
                else: i=np.searchsorted(a,t0,side='right');ex=int(np.searchsorted(T,a[i],side='right'))-1-j if i<len(a) else n-1
                o[f'зустрічний сетап M{F}+{nm}']=run(b,None,max(ex,0))
        for D in(1,3,5,10,20): o[f'тримати {D} дн']=run(b,None,fi(dd>=D))
        half={}
        q1=o['ціль 1R'][0]
        for k in('ціль 3R','ціль 5R','ціль 10R','БУ після 1R, ціль 5R','БУ після 1R, ціль 10R','після 1R стоп під мін. за 1 день','після 1R стоп під мін. за 3 дні','трейл на 2R від піка','тримати 10 дн','тримати 20 дн'): half['½ на 1R + '+k]=(.5*q1+.5*o[k][0],o[k][1])
        o.update(half);pk=u[:min(st0,n)].max() if st0 else 0
        R.append(dict(s=s,f=x.f,now=x.now,sd=sd,m98=x.m98,m95=x.m95,cs=cs,peak60=pk,**{k:a[0]-cs for k,a in o.items()}))
    return pd.DataFrame(R)
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1))
    q=q.sort_values('now').reset_index(drop=True);q.to_pickle('exit98.pkl');q['w']=q.now.dt.strftime('%G%V');q['yr']=q.now.dt.year;E=[c for c in q.columns if c not in('s','f','now','sd','m98','m95','cs','peak60','w','yr')]
    u=lambda v:v[~(v.groupby(['s','sd']).now.diff()<pd.Timedelta('24h'))]
    a=u(q[q.m98]);b=u(q[q.m95]);print('98%:',len(a),'пік до стопа: ',{k:round((a.peak60>=k).mean()*100,1) for k in(1,2,3,5,10,20)},'| 95%:',len(b),{k:round((b.peak60>=k).mean()*100,1) for k in(1,2,3,5,10,20)})
    r=[]
    for k in E:
        y=a[k];e=y.cumsum();P=[a.yr<2020,a.yr.between(2020,2022),a.yr>=2023];r.append((k,y.mean(),tt(y,a.w),(y>0).mean(),y[y>0].sum()/-y[y<0].sum(),(e.cummax()-e).max(),y.max(),*[y[p].mean() for p in P],b[k].mean()))
    r=pd.DataFrame(r,columns='вихід сер t плюс% PF просадка макс до20 20-22 23-26 фільтр95'.split()).sort_values('сер',ascending=False);print(r.round(2).to_string(index=False))
    print('кореляція рангів виходів між періодами',r[['до20','20-22','23-26','фільтр95']].corr('spearman').round(2).to_string())
