"""Дослідження: хвилинні свічки Dukascopy (bid) за осінь 2026. До бота не під'єднано."""
import sys,time,lzma,numpy as np,pandas as pd,requests
s=sys.argv[1];f={'GER40':'DEUIDXEUR'}.get(s,s);R=[];miss=[]
for d in pd.date_range('2026-06-15','2026-12-29'):
    if d.dayofweek==5: continue
    w=1.;ok=False
    for _ in range(9):
        try:
            r=requests.get(f'https://datafeed.dukascopy.com/datafeed/{f}/{d.year}/{d.month-1:02d}/{d.day:02d}/BID_candles_min_1.bi5',timeout=30,headers={'User-Agent':'Mozilla/5.0'})
            if r.status_code==404: ok=True;break
            if r.status_code==200:
                ok=True
                if r.content:
                    a=np.frombuffer(lzma.decompress(r.content),dtype=[('t','>i4'),('o','>i4'),('c','>i4'),('l','>i4'),('h','>i4'),('v','>f4')]);a=a[a['v']>0];R.append(pd.DataFrame({k:a[k].astype(float)*(1e-3 if s=='GER40' else 1e-5) for k in'ohlc'},index=int(d.timestamp())//60+a['t']//60))
                break
        except Exception: pass
        time.sleep(w);w=min(w*2,40)
    if not ok: miss.append(str(d.date()))
    time.sleep(.2)
k=pd.concat(R).sort_index();np.savez_compressed(f'data/{s}_m1.npz',t=k.index.values.astype('int64'),**{c:k[c].values for c in'ohlc'});print('ГОТОВО',s,len(k),pd.to_datetime(k.index[[0,-1]]*60,unit='s'),k.c.iloc[-1],'пропущено',miss)
