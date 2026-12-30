# З НУЛЯ. Єдина база: H1 і денні бари (день закривається о 17:00 Нью-Йорка)
import numpy as np,pandas as pd,glob,os
H='/home/claude/'
def npz(f):
    z=np.load(f);t=z['t'];u='s' if t[-1]>1e9 and t[-1]<1e11 else 'm' if t[-1]<1e9 else 'ms'
    d=pd.DataFrame({c:z[c].astype(float) for c in'ohlc'},index=pd.to_datetime(t,unit=u));return d[~d.index.duplicated()].sort_index()
def h1(d): return d.groupby(d.index.floor('h')).agg(dict(o='first',h='max',l='min',c='last'))
M={}
for f in glob.glob(H+'fxh1/*_h1.npz'): M[os.path.basename(f)[:6]]=npz(f)
new={'GER40':'DEUIDXEUR','JP225':'JPNIDXJPY','OIL':'LIGHTCMDUSD','US500':'USA500IDXUSD','NAS100':'USATECHIDXUSD','XAUUSD':'XAUUSD'};old={'GER40':'DAX','JP225':'JP225','OIL':'OIL','US500':'SPX','NAS100':'NAS','XAUUSD':'XAU'}
for k,v in new.items():
    a=h1(npz(H+f'newdata/{v}_m5.npz'));b=h1(pd.read_pickle(H+f'w/m5/{old[k]}.pkl'));x=a.index[0];b=b[b.index<x]
    # tz старих даних: порівняння на спільному шматку
    bb=h1(pd.read_pickle(H+f'w/m5/{old[k]}.pkl'));best=None
    if bb.index[-1]>x+pd.Timedelta('60d'):
        ra=np.log(a.c).diff()
        best=max((ra.corr(np.log(bb.c).diff().shift(freq=f'{s}h')),s) for s in range(-10,11));b.index=b.index+pd.Timedelta(hours=best[1])
    b=b[b.index<x];gap=a.o.iloc[0]/b.c.iloc[-1];print(k,'зсув',best,'стик',b.index[-1],x,round(gap,4));M[k]=pd.concat([b*(gap if abs(gap-1)>.2 else 1),a])
for f in glob.glob(H+'unseen/*.npz'): M[{'AUSIDXAUD':'AUS200','BRENTCMDUSD':'BRENT','BTCUSD':'BTC','COPPERCMDUSD':'COPPER','ETHUSD':'ETH','EUSIDXEUR':'EU50','FRAIDXEUR':'FRA40','GBRIDXGBP':'UK100','HKGIDXHKD':'HK50','USA30IDXUSD':'US30','USSC2000IDXUSD':'US2000','XAGUSD':'XAG'}[os.path.basename(f).split('_')[0]]]=h1(npz(f))
D={}
for k,d in M.items():
    d=d[(d.o>0)&(d.l>0)];d=d[(d.h!=d.l)|(d.c!=d.o)];ny=d.index.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7)
    M[k]=d.assign(ny=ny);x=d.groupby(ny.normalize()).agg(dict(o='first',h='max',l='min',c='last'));n=d.groupby(ny.normalize()).size()
    x=x[(x.index.dayofweek<5)|(k in('BTC','ETH'))] if k in('BTC','ETH') else x[x.index.dayofweek<5];D[k]=x[n.reindex(x.index)>=4]
pd.to_pickle((M,D),'base.pkl')
for k,d in sorted(D.items()): r=np.log(d.c).diff();print(k,d.index[0].date(),d.index[-1].date(),len(d),'вол',round(r.std()*16,3),'макс день',round(r.abs().max(),3),r.abs().idxmax().date())
