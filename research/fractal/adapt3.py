import io,contextlib,re
src=open('adapt2.py').read()
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.index("rep('усі'")])
import numpy as np,pandas as pd
import adapt as AD
B=pd.read_pickle('adapt.pkl');num,bo,IX=AD.num,AD.bo,AD.IX;F=B[num].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan);base=B.now<'2026-09-01';Z=np.zeros((len(B),len(num)))
for i,c in enumerate(num): r=np.sort(F[c][base].dropna().values);v=np.searchsorted(r,F[c].values)/len(r)-.5;Z[:,i]=np.where(F[c].isna(),0,v)*2
E=[B[c].fillna(False).astype(bool).values*.8-.4 for c in bo]+[B.s.isin(g).values*1. for g in(IX,['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY'],['XAU','XAGUSD','COPPERCMDUSD'],['OIL','BRENTCMDUSD'],['BTCUSD','ETHUSD'])]+[(B.sd>0).values*.8-.4]+[B.hour.between(a,b-1).values*.8 for a,b in((0,9),(9,12),(12,15),(15,18),(18,24))]
X=np.column_stack([Z]+E).astype(np.float32);k=(B.now>='2026-09-01').values;X=X[k];B=B[k].reset_index(drop=True);y=B.win.values;kn=B.known.values.astype('datetime64[ns]');now=B.now.values.astype('datetime64[ns]');day=B.now.dt.normalize().values;DD=((X[:,None,:]-X[None])**2).sum(2)
key=['s','f','now','sd']
def knn(K,hl,yy=y,nosame=False,sub=None):
    D=DD if sub is None else ((X[:,sub][:,None,:]-X[:,sub][None])**2).sum(2);p=np.full(len(B),np.nan)
    for d in np.unique(day):
        i=np.flatnonzero(day==d);tr=np.flatnonzero(kn<d)
        if len(tr)<150: continue
        if nosame: tr=tr[now[tr]<d-np.timedelta64(5,'D')]
        if len(tr)<150: continue
        w=.5**((d-now[tr])/np.timedelta64(1,'D')/hl);kk=min(K,len(tr)//3);nn=np.argpartition(D[np.ix_(i,tr)],kk,axis=1)[:,:kk];p[i]=(w[nn]*yy[tr][nn]).sum(1)/w[nn].sum(1)
    return p
def go(n,p,shares=(.5,.25,.1)):
    A['z']=A[key].merge(B[key].assign(z=p),on=key,how='left').z.values;o=[]
    for s in shares:
        z=pos(A[pick('z',s)&T]);m=[round((v>=1).mean()*100) for _,v in z.groupby(z.now.dt.month).pk];o.append(f'{s:.0%}: {len(z)} вр {(z.pk>=1).mean():.1%} {m} стеля {z.c.mean():.2f} 1R PF {PF(z.r1):.2f} 3R PF {PF(z.r3):.2f}')
    print(f'{n:26s}',' | '.join(o))
for K in(20,40,60,100,200):
    for hl in(7,30,999): go(f'K={K} пам\'ять {hl}д',knn(K,hl))
go('без останніх 5 днів',knn(60,30,nosame=True))
rg=np.random.default_rng(0);q=B.sort_values(['s','sd','now']);mv=((q.s!=q.s.shift())|(q.sd!=q.sd.shift())|((q.now-q.now.shift())>pd.Timedelta('6h'))).cumsum().reindex(B.index).values;G={};[G.setdefault(m,[]).append(i) for i,m in enumerate(mv)];o=[]
P0=knn(60,30)
def hit(p,yy,share=.25):
    t=(B.now>='2026-10-01').values&np.isfinite(p);r=pd.Series(p[t]).groupby(day[t]).rank(pct=True).values;return yy[t][r>1-share].mean()
real=hit(P0,y)
sz={}
for m,i in G.items(): sz.setdefault((B.now[i[0]].month,len(i)),[]).append(i)
for _ in range(60):
    yy=y.copy()
    for L in sz.values():
        for a,b in zip(L,rg.permutation(len(L))): yy[L and a]=y[L[b]]
    o.append(hit(knn(60,30,yy),yy))
print('справжнє (25% щодня)',round(real,3),'пустушка',np.mean(o).round(3),'95%',np.quantile(o,.95).round(3),'макс',max(o),'частка≥',np.mean(np.array(o)>=real))
# що саме воно вибирало
A['z']=A[key].merge(B[key].assign(z=P0),on=key,how='left').z.values;pk_=pick('z',.25)&T;D={'вчора за нас':A.yday_dir>.4,'вчора проти':A.yday_dir<-.4,'день пройшов >0.8':A.day_used>.8,'середина тижня':A.pos_week.between(.3,.7),'волатильно':A.vol4h>1.3,'стоп >0.25':A.stop_atr>.25,'стоп <0.1':A.stop_atr<.1,'індекси':A.s.isin(IX),'лонг':A.sd>0,'WT H4 за нас':A.dwt_240>0,'тренд D20 за':A.trend_d20>0,'перша спроба':A.try_n==0,'знято вчора':A.sweep_day.astype(bool),'9-18':A.hour.between(9,17),'дешевий спред':A.cs<=.1}
print(pd.DataFrame({n:{**{f'{m} вибр':round(v[pk_&(A.now.dt.month==m)].mean(),2) for m in(10,11,12)},'усі':round(v[T].mean(),2)} for n,v in D.items()}).T.to_string())
A.to_pickle('adapt3.pkl')
