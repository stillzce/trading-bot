import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True);SS=list(q.s.unique());CR=['SPX','DAX','JP225','XAU','EURUSD','GBPUSD','USDJPY','AUDUSD','OIL','COPPERCMDUSD','BTCUSD']
def wt(b):
    a=(b.h+b.l+b.c)/3;e=a.ewm(span=14,adjust=False).mean();d=(a-e).abs().ewm(span=14,adjust=False).mean();return ((a-e)/(.015*d)).ewm(span=28,adjust=False).mean()
def feat(s):
    d,_=get(s);z=q[q.s==s];n=z.now.values.astype('datetime64[ns]');sd=z.sd.values;F={}
    for m in(5,15,30,60,240,1440):
        b=d if m==5 else X.res(d,m);E=b.index.values.astype('datetime64[ns]')+np.timedelta64(m,'m');k=np.maximum(np.searchsorted(E,n,side='right')-1,0);c=b.c;at=(b.h-b.l).rolling(20).mean();dl=c.diff();rs=dl.clip(lower=0).ewm(alpha=1/14).mean()/dl.abs().ewm(alpha=1/14).mean()-.5
        w=wt(b);g={'wt':w,'dwt':w.diff(3),'rsi':rs,'e20':(c-c.ewm(span=20).mean())/at,'e100':(c-c.ewm(span=100).mean())/at,'b1':(b.c-b.o)/at,'b2':((b.c-b.o)/at).shift(1),'eff':(c-c.shift(20))/c.diff().abs().rolling(20).sum()}
        for a,v in g.items(): F[f'{a}_{m}']=v.values[k]*sd
        for a,v in(('volr',at/at.rolling(100).mean()),('rng1',(b.h-b.l)/at),('ac',c.diff().rolling(50).corr(c.diff().shift(1)))): F[f'{a}_{m}']=v.values[k]
    return pd.DataFrame(F,index=z.index).astype('float32')
def cross(s):
    d,_=get(s);c=d.c;T=c.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');v=c.pct_change().rolling(5760).std().values;n=q.now.values.astype('datetime64[ns]');k=np.searchsorted(T,n,side='right')-1;ok=(k>6000);F={}
    kk=np.maximum(k,0);ok&=(n-T[kk])<np.timedelta64(6,'h')
    for h,w in((1,12),(4,48),(24,288),(120,1440)):
        r=c.pct_change(w).values/(v*np.sqrt(w));y=np.where(ok,r[kk],np.nan);F[f'x_{s}_{h}']=y*q.sd.values;
        if h in(4,24): F[f'raw_{s}_{h}']=y
    return pd.DataFrame(F).astype('float32')
if __name__=='__main__':
    with Pool(2) as p: A=pd.concat(p.map(feat,SS,chunksize=1)).sort_index();B=pd.concat(p.map(cross,CR,chunksize=1),axis=1)
    # чи працювали сетапи останнім часом: лише ті, що старші за 10 днів
    W=pd.DataFrame(index=q.index);hit=(q.r1>0).values*1.;now=q.now.values
    def past(ix,name):
        t=now[ix];cs=np.r_[0,np.cumsum(hit[ix])]
        for D in(30,90): b=np.searchsorted(t,t-np.timedelta64(10,'D'));a=np.searchsorted(t,t-np.timedelta64(10+D,'D'));W.loc[ix,f'{name}_{D}']=np.where(b-a>=15,(cs[b]-cs[a])/np.maximum(b-a,1),np.nan)
    past(np.arange(len(q)),'work_all')
    for sd in(1,-1): past(np.flatnonzero(q.sd.values==sd),'work_side')
    for s in SS: past(np.flatnonzero(q.s.values==s),'work_mkt')
    pd.concat([A,B,W.astype('float32')],axis=1).to_pickle('one1X.pkl');print(A.shape,B.shape,W.describe().round(3).to_string())
