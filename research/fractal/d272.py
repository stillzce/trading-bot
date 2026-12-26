import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.tree import DecisionTreeClassifier as DT
from sklearn.ensemble import RandomForestClassifier as RF
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True);N=pd.read_pickle('one1X.pkl');y=(q.peak>=1).values*1
Z=pd.concat([q.drop(columns=['s','e','sl','r1','r3','r5','peak','g3','g5','g10','now']).apply(pd.to_numeric,errors='coerce').astype('float32').replace([np.inf,-np.inf],np.nan),N.replace([np.inf,-np.inf],np.nan)],axis=1);print('ознак',Z.shape[1])
M=q.now.dt.to_period('M').astype(str).values;D=M=='2026-12';print('грудень',D.sum(),y[D].sum())
# 1) поодинці
def z(m):
    a=Z[m&(y==1)];b=Z[m&(y==0)];return (a.mean()-b.mean())/np.sqrt(a.var()/a.count()+b.var()/b.count())
zd=z(D);others=['2026-%02d'%i for i in range(1,12)];zo=pd.concat([z(M==m) for m in others],axis=1);o=zd.abs().sort_values(ascending=False)
print('|z|>2 у грудні:',(zd.abs()>2).sum(),'випадково чекали б ~',round(Z.shape[1]*.046))
for c in o.index[:14]: a=Z[c][D&(y==1)].mean();b=Z[c][D&(y==0)].mean();print(f'{c:20s} z {zd[c]:+.1f} добрі {a:.2f} погані {b:.2f} | той самий знак у {int((np.sign(zo.loc[c])==np.sign(zd[c])).sum())} з 11 місяців 2026, середнє z {zo.loc[c].mean():+.2f}')
t=o.index[:14];print('топ-14: однаковий знак у середньому',round(np.mean([(np.sign(zo.loc[c])==np.sign(zd[c])).mean() for c in t]),2))
# 2) правило, що ловить грудень
X=Z.fillna(Z.median()).values
def rep(nm,p,thr=.5):
    k=p>=thr;f=lambda m:f'{y[m&k].sum()} з {(m&k).sum()} = {y[m&k].mean():.0%} (спіймано {y[m&k].sum()/y[m].sum():.0%} добрих; без фільтра {y[m].mean():.0%})';print(nm,'ГРУДЕНЬ',f(D),'| ЛИСТОПАД',f(M=='2026-11'),'| ЖОВТЕНЬ',f(M=='2026-10'),'| січ-вер',f(np.isin(M,others[:9])),'| 2025',f((q.now.dt.year==2025).values))
for dp in(3,5,8,None): rep(f'дерево {dp}',DT(max_depth=dp,min_samples_leaf=1 if dp is None else 4,random_state=0).fit(X[D],y[D]).predict_proba(X)[:,1])
rep('ліс',RF(500,min_samples_leaf=2,random_state=0,n_jobs=2).fit(X[D],y[D]).predict_proba(X)[:,1])
# те саме для кожного місяця 2026: правило з місяця m -> наступний місяць
r=[]
for a,b in zip(others,others[1:]+['2026-12']): p=DT(max_depth=8,min_samples_leaf=4,random_state=0).fit(X[M==a],y[M==a]).predict_proba(X)[:,1]>=.5;r.append((a,y[(M==a)&p].mean(),y[(M==b)&p].mean(),y[M==b].mean()))
r=pd.DataFrame(r,columns='місяць свій наступний без'.split());print(r.round(2).to_string(index=False));print(r[['свій','наступний','без']].mean().round(3).to_dict())
# 3) чесні фільтри, що вчились до грудня
B=pd.read_pickle('cut2.pkl');P=np.load('one_P.npy')
for c in(.9,.95,.98): k=D&(B['P']>B['T'][c]);print('фільтр 1',c,k.sum(),y[k].sum())
for c in(.5,.8,.9): th=np.nanquantile(P[q.now.dt.year.values==2025],c);k=D&(P>th);print('фільтр 2',c,k.sum(),y[k].sum());k&=B['P']>B['T'][.98];print('  обидва 98',k.sum(),y[k].sum(),q[k].groupby('s').size().to_dict())
k=D&(q.cs<=.1).values;print('спред<=0.1R',k.sum(),y[k].sum())
