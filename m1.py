"""Дослідження: хвилинні свічки Dukascopy (bid) за осінь 2026. До бота не під'єднано."""
import sys,time,json,numpy as np,pandas as pd,requests
s=sys.argv[1];ins={'GER40':'DEU.IDX/EUR'}.get(s,s[:3]+'/'+s[3:]);S=requests.Session();S.headers.update({'User-Agent':'Mozilla/5.0','Referer':'https://freeserv.dukascopy.com/2.0/?path=chart/index'})
out={};t=int(pd.Timestamp('2026-12-29').timestamp()*1000);stop=int(pd.Timestamp('2026-06-20').timestamp()*1000);bad=0;t0=time.time()
while t>stop and time.time()-t0<1500:
    try:
        x=S.get('https://freeserv.dukascopy.com/2.0/index.php',timeout=25,params={'path':'chart/json3','splits':'true','stocks':'true','time_direction':'P','jsonp':'_c','last_update':t,'offer_side':'B','interval':'1MIN','instrument':ins,'limit':1000}).text;j=json.loads(x[x.index('['):x.rindex(']')+1]);n=min(y[0] for y in j)
        for y in j: out[y[0]]=y[1:5]
        if n>=t: break
        t=n;bad=0
    except Exception as e:
        bad+=1;print(type(e).__name__,flush=True);time.sleep(min(3*bad,40))
        if bad>10: break
    time.sleep(1)
k=pd.DataFrame.from_dict(out,orient='index',columns=list('ohlc')).astype(float).sort_index();np.savez_compressed(f'data/{s}_m1.npz',t=(k.index.values//60000).astype('int64'),**{c:k[c].values for c in'ohlc'});print('ГОТОВО',s,len(k),pd.to_datetime(k.index[[0,-1]],unit='ms'),k.c.iloc[-1])
