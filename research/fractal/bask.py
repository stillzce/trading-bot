import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from month import lm
FX={'EURUSD':1,'GBPUSD':1,'AUDUSD':1,'NZDUSD':1,'USDCAD':-1};IDX=[['NAS100','US500','GER40'],['QQQ','SPY','GER40']]
def sec(s): z=np.load(f'sec/{s}_s15.npz');d=pd.DataFrame({c:z['b'+c].astype(float) for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();return X.res(d,1)
def m1(s): z=np.load(f'/home/claude/rs2/data/{s}_m1.npz');d=pd.DataFrame({c:z[c] for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t']*60,unit='s',utc=True)));return d[~d.index.duplicated()].sort_index()
def fl(s): z=np.load(f'flow/{s}.npz');d=pd.DataFrame({c:z[c].astype(float) for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();return d[d.index>='2026-08-01']
def feats(q,P,ix):
    C=pd.DataFrame({s:np.log(d.c) for s,d in P.items()}).sort_index();C=C[C.index.dayofweek<5].ffill(limit=10);r=C.diff();v=r.abs().rolling(1440,min_periods=300).mean().shift(1);z=(r/v).clip(-15,15);T=C.index.values;out={}
    g={}
    for s in P:
        if s in FX: o=[(k,FX[k]*FX[s]) for k in FX if k in P and k!=s]
        elif s=='XAUUSD': o=[(k,FX[k]) for k in FX if k in P]
        else: o=[(k,1) for k in ix if k in P and k!=s]
        b=sum(z[k]*w for k,w in o)/len(o)*np.sqrt(len(o))**.5;b=b.fillna(0);p=b.cumsum();B={}
        for m in(1,3,5,15,30,60):
            x=p.resample(f'{m}min').agg(['first','max','min','last']).dropna().set_axis(list('ohlc'),axis=1);x=x+1e4;B[m]=((x.index+pd.Timedelta(minutes=m)).values,np.asarray(X.wt(x)))
        g[s]=(p.values,z[s].fillna(0).cumsum().values,B)
    F=[]
    for x in q.itertuples():
        if x.s not in g: F.append({});continue
        p,o,B=g[x.s];i=np.searchsorted(T,np.datetime64(x.now)-np.timedelta64(1,'m'),side='right')-1;f={}
        if i<2000: F.append(f);continue
        for w in(5,15,30,60,240): f[f'own{w}']=x.sd*(o[i]-o[i-w])/w**.5;f[f'bas{w}']=x.sd*(p[i]-p[i-w])/w**.5;f[f'res{w}']=f[f'own{w}']-f[f'bas{w}']
        a=x.sd*o[i-60:i+1];k=int(np.argmin(a));b=x.sd*p[i-60:i+1];f['bot_age']=60-k;f['bas_age']=60-int(np.argmin(b));f['bas_low']=(b[k]-b[:k+1].min())/60**.5 if k else 0;f['bas_reb']=(b[-1]-b.min())/60**.5;f['own_reb']=(a[-1]-a.min())/60**.5;f['reb_dif']=f['own_reb']-f['bas_reb']
        h=x.sd*o[i-240:i+1];hb=x.sd*p[i-240:i+1];f['corr']=np.corrcoef(np.diff(h),np.diff(hb))[0,1]
        for m,(en,w) in B.items():
            j=np.searchsorted(en,np.datetime64(x.now),side='right')-1;f[f'bwt{m}']=x.sd*w[j] if j>50 else np.nan
        F.append(f)
    return pd.DataFrame(F,index=q.index)
if __name__=='__main__':
    d=pd.read_pickle('d720.pkl');P={s:sec(s) for s in list(FX)+['XAUUSD','NAS100','US500','GER40']};fd=feats(d,P,IDX[0]);D=d.join(fd);D['c']=D.spr
    n=pd.read_pickle('nine.pkl');n=n[n.now<'2026-12-01'].reset_index(drop=True);P2={**{s:lm(s)[lambda x:x.index>='2026-08-01'] for s in('EURUSD','GBPUSD','XAUUSD')},**{s:m1(s)[lambda x:x.index>='2026-08-01'] for s in('AUDUSD','NZDUSD','USDCAD','GER40')},'QQQ':fl('QQQ'),'SPY':fl('SPY')};n=n.join(feats(n,P2,IDX[1]))
    D.to_pickle('bk_d.pkl');n.to_pickle('bk_n.pkl')
