# «комбінація правил під критерій ринку, актив»: для КОЖНОГО активу щороку шукаємо найкращі поєднання умов на минулому і торгуємо ними наступний рік
import numpy as np,pandas as pd,itertools,warnings,sys;warnings.filterwarnings('ignore')
from multiprocessing import Pool
K=['s','f','now','sd'];a=pd.read_pickle('ms.pkl').drop_duplicates(K);b=pd.read_pickle('why.pkl').drop_duplicates(K);q=a.merge(b[K+['news_age','vol_ratio','vol_pct','round_ahead','day1st']],on=K,how='left').sort_values('now').reset_index(drop=True)
Y=q.now.dt.year.values;h=q.now.dt.hour;q['y']=(q.peak>=1)*1.
def T3(x): r=x.groupby([q.s,Y]).rank(pct=True) if 0 else x.groupby(q.s).transform(lambda v:v.rolling(400,min_periods=100).rank(pct=True));return r
C={'ніч 0–9':h<9,'день 9–15':(h>=9)&(h<15),'США 15–19':(h>=15)&(h<19),'вечір 19+':h>=19,'лонг':q.sd>0,'шорт':q.sd<0,'вхід M5':q.f==5,'вхід M15–30':q.f.between(10,30),'вхід H1+':q.f>=60}
for m,n in((60,'H1'),(240,'H4'),(1440,'D')): C[f'{n} за нас']=q[f'dir{m}']>0;C[f'{n} проти']=q[f'dir{m}']<0;C[f'знято свінг {n}']=q[f'sw{m}'].astype(bool)
for c,n in(('vol_ratio','волатильність зараз'),('vol_pct','волатильність режим'),('cs','спред до стопа'),('pos240','місце в H4'),('pos1440','місце в D')): r=T3(q[c].astype(float));C[n+' низ']=r<.34;C[n+' верх']=r>.66
C['перший сетап дня']=q.day1st.fillna(0).astype(float)>0
N=list(C);X=np.array([C[n].fillna(False).values for n in N]);U=[()]+[(i,) for i in range(len(N))]+list(itertools.combinations(range(len(N)),2))+list(itertools.combinations(range(len(N)),3))
def go(arg):
    s,seed,win=arg;m=np.flatnonzero((q.s==s).values);y=q.y.values[m].copy();yy=Y[m];x=X[:,m]
    if seed is not None: rng=np.random.default_rng(seed);y=rng.permutation(y)
    M=[];
    for u in U[1:]:
        z=np.logical_and.reduce(x[list(u)])
        if z.sum()>=60: M.append((u,z))
    Z=np.array([z for _,z in M]);res=[]
    for yr in range(2014,2027):
        tr=(yy<yr)&(yy>=yr-win);te=yy==yr
        if tr.sum()<400 or te.sum()<30: continue
        n=Z[:,tr].sum(1);p=(Z[:,tr]@y[tr])/np.maximum(n,1);b=y[tr].mean();t=(p-b)*np.sqrt(n)*2;t[n<50]=-9;top=np.argsort(-t)[:10];pick=np.zeros(te.sum());
        for k in top: pick+=Z[k,te]
        bad=np.argsort(t+99*(n<50))[:10];neg=np.zeros(te.sum())
        for k in bad: neg+=Z[k,te]
        res.append(pd.DataFrame({'i':m[te],'pick':pick,'neg':neg,'y':y[te],'trp':p[top].mean(),'best':'+'.join(N[v] for v in M[top[0]][0])}))
    return pd.concat(res).assign(s=s) if res else None
if __name__=='__main__':
    print('сетапів',len(q),'поєднань на актив',len(U))
    S=sorted(q.s.unique())
    with Pool(2) as p:
        for win in(4,20):
            for seed in(None,1,2):
                r=pd.concat([x for x in p.map(go,[(s,seed,win) for s in S],chunksize=1) if x is not None],ignore_index=True)
                w=r.pick>=1;w3=(r.pick>=1)&(r.neg==0);d=q.loc[r.i];lab='СПРАВЖНІ' if seed is None else 'перемішані (пустушка)'
                net=lambda g:' '.join(f"{t} {(d[t].values[g]-d.cs.values[g]).mean():+.3f}" for t in('r1','r3','r5'))
                cc=d.cs.values<=.1
                print(f"\nпам'ять {win} р. | {lab}: у минулому {r.trp.mean():.1%} → наступний рік {r.y[w].mean():.1%} (n{w.sum()}), усі {r.y.mean():.1%}; без «поганих» {r.y[w3].mean():.1%} (n{w3.sum()}); погані {r.y[r.neg>=1].mean():.1%}"+(f" | чисто, спред≤0.1: відібрані {net((w3&cc).values)}; усі {net(cc)}" if seed is None else ''))
                if seed is None:
                    print('  роки:',' '.join(f"{y}:{(g.mean()-r.y[Y[r.i]==y].mean())*100:+.1f}" for y,g in r[w3].groupby(Y[r.i[w3]]).y));z=r[w3].groupby('s').y.mean()-r.groupby('s').y.mean();print('  активи, пункти:',(z*100).round(1).sort_values().to_dict())
