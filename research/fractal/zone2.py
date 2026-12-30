# саме випадок #147: вхід M1–M3, над входом M15/M30/H1 FVG, що ще формується (свічка не закрита)
import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from reent2 import forming,load
Z=pd.read_pickle('zone1.pkl');Z=Z[Z.k!='old']
def one(a):
    k,s=a;d=load(k,s);te=(d.index+pd.Timedelta(minutes=1)).values;q=Z[(Z.k==k)&(Z.s==s)].copy()
    for m in(15,30,60):
        b=X.res(d,m);BF=(b,(b.index+pd.Timedelta(minutes=m)).values);q[f'fo{m}']=[forming(BF,m,J,sd,e,abs(e-sl),te,d,1) if J>3000 else 0 for J,sd,e,sl in zip(np.searchsorted(te,q.now.values,side='right'),q.sd,q.e,q.sl)]
    return q
if __name__=='__main__':
    with Pool(2) as p: r=pd.concat(p.map(one,[tuple(x) for x in Z[['k','s']].drop_duplicates().values],chunksize=1),ignore_index=True)
    r['y']=(r.pk>=1)*1.;r['y3']=(r.pk>=3)*1.;r['wk']=r.now.dt.to_period('W').astype(str);r['g5']=np.where(r.pk>=5,5,-1.)-r.cs;r['g1']=np.where(r.pk>=1,1,-1.)-r.cs
    def T(a,b,c): z=pd.concat([(a[c]-a[c].mean()).groupby(a.wk).sum()/len(a),-(b[c]-b[c].mean()).groupby(b.wk).sum()/len(b)]).groupby(level=0).sum();return (a[c].mean()-b[c].mean())/np.sqrt((z**2).sum())
    for t,g in(('вхід M1–M3',r.f<=3),('  золото',(r.f<=3)&r.s.isin(['XAUUSD','PAXG','XAUT'])),('вхід M5+',r.f>=5)):
        q=r[g];print(f'\n{t} n{len(q)} до1R {q.y.mean():.1%} до3R {q.y3.mean():.1%}')
        for n,m in(('формується M15',q.fo15==1),('формується M30',q.fo30==1),('формується H1',q.fo60==1),('будь-яка',(q.fo15+q.fo30+q.fo60)>0),('дві й більше',(q.fo15+q.fo30+q.fo60)>1)):
            a,b=q[m],q[~m]
            if len(a)>40: print(f"{n:18s} n{len(a):5d} +0.5 раніше −0.5 {a.half.mean():.1%} t{T(a,b,'half'):+.1f} | до1R {a.y.mean():.1%} t{T(a,b,'y'):+.1f} | до3R {a.y3.mean():.1%} t{T(a,b,'y3'):+.1f} | спред≤.1 n{(a.cs<=.1).sum()} чисто 1R {a.g1[a.cs<=.1].mean():+.3f} 5R {a.g5[a.cs<=.1].mean():+.3f}")
