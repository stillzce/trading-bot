import numpy as np,pandas as pd,glob
B=dict(EURNOK=6,EURSEK=5,USDNOK=6,USDSEK=5,GBPAUD=2,GBPCAD=2,GBPCHF=2,GBPJPY=1.8,NZDCAD=2.2,EURNZD=2.5,AUDNZD=2,AUDCHF=2.2,CADCHF=2.2,CADJPY=2,AUDCAD=2,EURAUD=1.8,EURCAD=1.8,AUDJPY=1.8,EURGBP=1.5,EURCHF=1.5,EURJPY=1.2,USDCAD=1.2,USDCHF=1.2)
COST=list(B)
def get(s):
    z=np.load(f'/home/claude/fxh1/{s}_h1.npz');d=pd.DataFrame({k:z[k].astype(float) for k in'ohlc'},index=pd.to_datetime(z['t']*(60 if z['t'][-1]<1e9 else 1),unit='s'));d.index=d.index.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7);d=d[~d.index.duplicated()].sort_index();return d[(d.index.dayofweek<5)&(d.o>0)],B[s]*1e-4
