import numpy as np,pandas as pd,pickle
HH='/home/claude/'
def npz(f):
    z=np.load(f);t=z['t'];u='s' if 1e9<t[-1]<1e11 else 'm' if t[-1]<1e9 else 'ms';d=pd.DataFrame({c:z[c].astype(float) for c in'ohlc'},index=pd.to_datetime(t,unit=u));return d[~d.index.duplicated()].sort_index()
def m15(d):
    d=d[(d.h!=d.l)|(d.c!=d.o)];return d.groupby(d.index.floor('15min')).agg(dict(o='first',h='max',l='min',c='last'))
o={'JP225':('JPNIDXJPY','JP225'),'OIL':('LIGHTCMDUSD','OIL'),'US500':('USA500IDXUSD','SPX'),'NAS100':('USATECHIDXUSD','NAS'),'XAUUSD':('XAUUSD','XAU'),'GER40':('DEUIDXEUR','DAX')};B={}
for k,(n,m) in o.items():
    a=m15(npz(HH+f'newdata/{n}_m5.npz'));b=pd.read_pickle(HH+f'w/m5/{m}.pkl');b.index=b.index+pd.Timedelta(hours=-3 if k!='GER40' else 0);b=m15(b);b=b[b.index<a.index[0]];B[k]=pd.concat([b,a])
for f,k in {'AUSIDXAUD':'AUS200','BRENTCMDUSD':'BRENT','BTCUSD':'BTC','COPPERCMDUSD':'COPPER','ETHUSD':'ETH','EUSIDXEUR':'EU50','FRAIDXEUR':'FRA40','GBRIDXGBP':'UK100','HKGIDXHKD':'HK50','USA30IDXUSD':'US30','USSC2000IDXUSD':'US2000','XAGUSD':'XAG'}.items(): B[k]=m15(npz(HH+f'unseen/{f}_2014_2026_m5.npz'))
for k in('EURUSD','GBPUSD'): B[k]=m15(npz(HH+f'fxdata/{k}_m5.npz'))
for k in('AUDUSD','NZDUSD','USDJPY'): B[k]=m15(npz(HH+f'newdata/{k}_m5.npz'))
for k in B:
    d=B[k];ny=d.index.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7);B[k]=d.assign(ny=ny);print(k,d.index[0].date(),len(d))
pickle.dump(B,open('b15.pkl','wb'),protocol=4)
