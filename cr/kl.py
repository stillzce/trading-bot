import io,sys,time,os,zipfile,requests,numpy as np,pandas as pd
s,y=sys.argv[1],int(sys.argv[2]);R=[]
for m in pd.period_range(f'{y-1}-07',f'{y+1}-01',freq='M'):
    u=f'https://data.binance.vision/data/futures/um/monthly/klines/{s}USDT/1m/{s}USDT-1m-{m}.zip'
    for i in range(5):
        try:
            r=requests.get(u,timeout=60)
            if r.status_code==404: print('немає',m);break
            z=zipfile.ZipFile(io.BytesIO(r.content));d=pd.read_csv(z.open(z.namelist()[0]),header=None,dtype=str);d=d[pd.to_numeric(d[0],errors='coerce').notna()].astype(float);R.append(d);break
        except Exception: time.sleep(3*i+1)
k=pd.concat(R).drop_duplicates(0).sort_values(0);os.makedirs('/home/claude/w/flow',exist_ok=True);np.savez(f'/home/claude/w/flow/{s}.npz',t=(k[0]//1000).astype('int64'),**{c:k[i].values for i,c in enumerate('ohlc',1)});print(s,y,len(k))
