import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].copy();q['n1']=q.r1-q.cs;q['n']=q.g3-q.cs;q['d']=q.now.dt.strftime('%y%m%d')
A,B,C=q.now<'2019',(q.now>='2019')&(q.now<'2023'),q.now>='2023';P=(('до19',A),('19-22',B),('23-26',C))
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
def show(t,k):
    print(f'{t:40s}',' | '.join(f'{n}: {k[m].mean():.0%} угод, 1R {(q.r1[m&k]>0).mean():.1%}, брутто {q.g3[m&k].mean():+.3f}, нетто {q.n[m&k].mean():+.3f} t{tt(q.n[m&k],q.d[m&k]):+.1f}' for n,m in P))
al=q.sd!=0;show('усі',al)
for a,b in((0,.03),(.03,.05),(.05,.1),(.1,.2),(.2,9)): show(f'спред {a}-{b}R',(q.cs>a)&(q.cs<=b))
IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD']
# кандидати: усі булеві ознаки + крайні 20% числових + година/день/бік/ТФ/клас
K={}
X=q.drop(columns=['s','e','sl','r1','r3','r5','peak','g3','g5','g10','n','n1','d','now','cs'])
for c in X:
    v=X[c]
    if v.dropna().nunique()<=2: K[c]=v.fillna(False).astype(bool)
    elif c in('f','sd','hour','dow'): pass
    else:
        v=pd.to_numeric(v,errors='coerce').replace([np.inf,-np.inf],np.nan);a,b=v[A].quantile([.2,.8]);K[c+' низ']=v<=a;K[c+' верх']=v>=b
for a,b in((0,9),(9,12),(12,15),(15,18),(18,24)): K[f'година {a}-{b}']=q.hour.between(a,b-1)
for i in range(5): K[f'день {i}']=q.dow==i
for f in sorted(q.f.unique()): K[f'M{f}']=q.f==f
for n,g in(('індекс',q.s.isin(IX)),('форекс',q.s.isin(['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY'])),('крипта',q.s.isin(['BTCUSD','ETHUSD'])),('сировина',q.s.isin(['XAU','XAGUSD','OIL','BRENTCMDUSD','COPPERCMDUSD']))):
    for sd in(1,-1): K[f'{n} {"лонг" if sd>0 else "шорт"}']=g&(q.sd==sd)
G=q.g3;ba=G[A].mean();R=[]
for c,k in K.items():
    if (k&A).sum()<800: continue
    r=[c]
    for _,m in P: y=G[m&k]-G[m].mean();r+=[(m&k).sum(),G[m&k].mean(),tt(y,q.d[m&k]) if len(y)>50 else np.nan]
    R.append(r)
r=pd.DataFrame(R,columns='умова n1 g1 t1 n2 g2 t2 n3 g3 t3'.split()).sort_values('t1');print('\nумов',len(r),'\nНАЙГІРШІ до 2019 (до спреду)');print(r.head(18).round(3).to_string(index=False))
print('погані в УСІХ трьох періодах (t<-1 кожен):');print(r[(r.t1<-1)&(r.t2<-1)&(r.t3<-1)].round(3).to_string(index=False));print('чисто випадково чекали б ~',round(len(r)*.16**3,1))
cc=np.corrcoef(r.t1,r.t2)[0,1],np.corrcoef(r.t2,r.t3)[0,1],np.corrcoef(r.t1,r.t3)[0,1];print('чи повторюється "погане" між періодами, кореляція',np.round(cc,2))
bad=r[r.t1<-2]['умова'].tolist();k=np.zeros(len(q),bool)
for c in bad: k|=K[c].values
k=pd.Series(k,q.index);print('\nумов у чорному списку (t<-2 до 2019):',len(bad));show('після чорного списку',~k);show('вирізане',k);ch=q.cs<=.05;show('лише дешеві (спред<=0.05R)',ch);show('дешеві + чорний список',ch&~k)
st=r[(r.t1<-1)&(r.t2<-1)]['умова'].tolist();k2=np.zeros(len(q),bool)
for c in st: k2|=K[c].values
k2=pd.Series(k2,q.index);print('погані в двох перших періодах:',st);show('без них (чесна перевірка лише 23-26)',~k2);show('дешеві і без них',ch&~k2)
# модель, що вчиться лише викидати погане (нетто)
from sklearn.ensemble import HistGradientBoostingRegressor as H
Z=X.apply(pd.to_numeric,errors='coerce').astype(float).replace([np.inf,-np.inf],np.nan);Z['cs']=q.cs;Z['ix']=q.s.isin(IX)*1.;p=pd.Series(np.nan,q.index);y=q.g3-q.cs
for yr in range(2016,2027):
    tr=q.now<pd.Timestamp(f'{yr}-01-01')-pd.Timedelta('14D');te=q.now.dt.year==yr;p[te]=H(max_iter=150,learning_rate=.03,max_leaf_nodes=10,min_samples_leaf=600,l2_regularization=30,random_state=1).fit(Z[tr],y[tr]).predict(Z[te])
z=q[p.notna()].copy();z['r']=p.groupby(q.now.dt.year).rank(pct=True);z['yr']=z.now.dt.year;print('\nмодель-відсіювач, 2016-2026:')
for a in(0,.5,.8,.9,.95,.98): v=z[z.r>a];w=v[v.yr>=2023];print(f'викинути {a:.0%}: n={len(v)} 1R {(v.r1>0).mean():.1%} брутто {v.g3.mean():+.3f} нетто {v.n.mean():+.3f} t{tt(v.n,v.d):+.1f} | 23-26 n={len(w)} брутто {w.g3.mean():+.3f} нетто {w.n.mean():+.3f} t{tt(w.n,w.d):+.1f} | спред {v.cs.median():.3f}')
v=z[z.r>.9];print(v.s.value_counts().head(8).to_dict(),v.sd.value_counts().to_dict(),v.f.value_counts().to_dict());print(v.groupby('yr').n.agg(['size','mean']).round(3).T.to_string())
