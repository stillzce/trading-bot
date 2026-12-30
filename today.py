"""Дослідження: останні дні хвилинок для графіків, які попросив Богдан 30.12. До бота не під'єднано."""
import sys,time,json,numpy as np,pandas as pd,requests
I={'XAUUSD':'XAU/USD','NAS100':'USATECH.IDX/USD','US500':'USA500.IDX/USD','GER40':'DEU.IDX/EUR'};S=requests.Session();S.headers.update({'User-Agent':'Mozilla/5.0','Referer':'https://freeserv.dukascopy.com/2.0/?path=chart/index'})
for s in('EURUSD','GBPUSD','XAUUSD','AUDUSD','NZDUSD','USDCAD','NAS100','US500','GER40'):
    out={};t=int(time.time()*1000);stop=int(pd.Timestamp('2026-12-27').timestamp()*1000);bad=0
    while t>stop and bad<8:
        try:
            x=S.get('https://freeserv.dukascopy.com/2.0/index.php',timeout=25,params={'path':'chart/json3','splits':'true','stocks':'true','time_direction':'P','jsonp':'_c','last_update':t,'offer_side':'B','interval':'1MIN','instrument':I.get(s,s[:3]+'/'+s[3:]),'limit':1000}).text;j=json.loads(x[x.index('['):x.rindex(']')+1]);n=min(y[0] for y in j)
            for y in j: out[y[0]]=y[1:5]
            if n>=t: break
            t=n;bad=0
        except Exception as e: bad+=1;time.sleep(3*bad)
        time.sleep(1)
    k=pd.DataFrame.from_dict(out,orient='index',columns=list('ohlc')).astype(float).sort_index();np.savez_compressed(f'data/{s}_now.npz',t=(k.index.values//60000).astype('int64'),**{c:k[c].values for c in'ohlc'});print(s,len(k),pd.to_datetime(k.index[[0,-1]],unit='ms'),flush=True)
