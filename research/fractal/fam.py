import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from exl import get
from t5 import mkt
def ctx(a):
    k,s=a
    if k=='old': d,_=get(s);d=d[~d.index.duplicated()].sort_index();st=5;q=pd.read_pickle('ms.pkl').query('s==@s')[['s','f','now','sd','e','sl','peak','cs','r1','r3','r5']].rename(columns={'peak':'pk','r1':'g1','r3':'g3','r5':'g5'})
    else: d,_,_=mkt(k,s);st=1;t=pd.read_pickle('t5_new.pkl');q=t[(t.s==s)&(t.k==k)][['s','f','now','sd','e','sl','pk','cs','g1','g3','g5']]
    q=q.dropna().reset_index(drop=True);t=q.now.values
    for m in(5,30,60):
        b=X.res(d,m) if m>st else d;en=(b.index+pd.Timedelta(minutes=m)).values;q[f'wt{m}']=np.r_[np.nan,np.asarray(X.wt(b))][np.searchsorted(en,t,side='right')]*q.sd
    dd=d.resample('1D').agg({'o':'first','h':'max','l':'min','c':'last'}).dropna();i=dd.index.searchsorted(q.now.dt.normalize());ok=i>6;q=q[ok].reset_index(drop=True);i=i[ok];rg=(dd.h-dd.l).rolling(5).mean().values
    q['d_prev']=q.sd*(dd.c.values[i-1]-dd.o.values[i-1])/rg[i-1];q['d_open']=q.sd*(q.e-dd.o.values[np.minimum(i,len(dd)-1)])/rg[i-1];q['k']=k;return q
if __name__=='__main__':
    H=pd.read_pickle('t5_new.pkl');K=[tuple(x) for x in H[['k','s']].drop_duplicates().values]+[('old',x) for x in pd.read_pickle('ms.pkl').s.unique()]
    with Pool(2) as p: q=pd.concat(p.map(ctx,K,chunksize=1),ignore_index=True)
    q.to_pickle('fam.pkl')
    q['wk']=q.now.dt.to_period('W').astype(str);IX=['NAS100','US500','GER40','QQQ','SPY','IWM','NAS','SPX','DAX','JP225','USA30IDXUSD','USSC2000IDXUSD','GBRIDXGBP','FRAIDXEUR','EUSIDXEUR','AUSIDXAUD','HKGIDXHKD'];ST='AAPL AMZN GOOGL META MSTR NVDA TSLA EWJ'.split()
    st=lambda y,w:f"{y.mean():+.3f}(t{y.sum()/np.sqrt((y.groupby(w).sum()**2).sum()):+.1f})"
    dec=q.k=='sec';new=~dec&(q.k!='old');old=q.k=='old';Y=q.now.dt.year
    r=((q.wt60>9)&(q.d_prev>.15));print('пороги грудня: верх третини wt60',q.wt60[dec].quantile(.66).round(1),'d_prev',q.d_prev[dec].quantile(.66).round(2));a,b=q.wt60[dec].quantile(.66),q.d_prev[dec].quantile(.66);r=(q.wt60>a)&(q.d_prev>b);r2=(q.wt30>q.wt30[dec].quantile(.66))&(q.wt5>q.wt5[dec].quantile(.66));r3=(q.wt60>0)&(q.d_prev>0)&(q.d_open>0)
    for t,g in(('ГРУДЕНЬ',dec),('січ–лис 2026: QQQ SPY IWM',new),('2008–2017, 12+ індексів M5+',old&(Y<2018)),('2018–2022',old&Y.between(2018,2022)),('2023–2026',old&(Y>=2023)),):
        print('\n##',t)
        for n,m in(('індекси: усі',q.s.isin(IX)),('індекси: H1↑ + вчора за нас',q.s.isin(IX)&r),('   лонги',q.s.isin(IX)&r&(q.sd>0)),('   шорти',q.s.isin(IX)&r&(q.sd<0)),('індекси: M30↑ + M5↑',q.s.isin(IX)&r2),('індекси: H1, вчора і сьогодні за нас (>0)',q.s.isin(IX)&r3),('акції: H1↑ + вчора за нас',q.s.isin(ST)&r),('НЕ індекси: H1↑ + вчора за нас',~q.s.isin(IX+ST)&r)):
            x=q[g&m&(q.cs<=.2)]
            if len(x)>25: print(f"{n:42s} n{len(x):5d} до1R {(x.pk>=1).mean():.1%} чисто 1R {st(x.g1-x.cs,x.wk)} 3R {st(x.g3-x.cs,x.wk)} 5R {st(x.g5-x.cs,x.wk)}")
