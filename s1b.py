"""Дослідження: 1-секундні свічки bid/ask з тіків Dukascopy за грудень 2026 (супровід від секунд). До бота не під'єднано."""
import lzma,sys,time,pickle,numpy as np,pandas as pd,requests
from concurrent.futures import ThreadPoolExecutor
s=sys.argv[1];F={'NAS100':'USATECHIDXUSD','US500':'USA500IDXUSD','GER40':'DEUIDXEUR'}.get(s,s);t0=time.time();miss=[]
def hour(t):
    u=f'https://datafeed.dukascopy.com/datafeed/{F}/{t.year}/{t.month-1:02d}/{t.day:02d}/{t.hour:02d}h_ticks.bi5';w=1.5
    while time.time()-t0<float(sys.argv[6]):
        try:
            r=requests.get(u,timeout=30,headers={'User-Agent':'Mozilla/5.0'})
            if r.status_code==404 or (r.status_code==200 and not r.content): return None
            if r.status_code==200:
                a=np.frombuffer(lzma.decompress(r.content),dtype=[('t','>i4'),('a','>i4'),('b','>i4'),('va','>f4'),('vb','>f4')]);k=a['t']//1000;d=pd.DataFrame({'k':k,'a':a['a'].astype('int32'),'b':a['b'].astype('int32')}).groupby('k').agg(bo=('b','first'),bh=('b','max'),bl=('b','min'),bc=('b','last'),ah=('a','max'),al=('a','min'),ac=('a','last'),ao=('a','first'));d.index=int(t.timestamp())+d.index.to_numpy();return d
        except Exception: pass
        time.sleep(w);w=min(w*1.7,30)
    miss.append(str(t));return None
FR,TO,TAG,NT=sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5])
H=[t for t in pd.date_range(FR,TO,freq='1h') if not(t.dayofweek==5 or (t.dayofweek==6 and t.hour<21) or (t.dayofweek==4 and t.hour>=23))]
with ThreadPoolExecutor(NT) as p: R=[x for x in p.map(hour,H) if x is not None]
d=pd.concat(R).sort_index();o={'t':np.diff(d.index.values,prepend=0).astype('int64')};o['bc']=np.diff(d.bc.values,prepend=0).astype('int32')
for c in('bo','bh','bl','ac','ah','al','ao'): o[c]=(d[c].values-d.bc.values).astype('int32')
z=lzma.compress(pickle.dumps(o,protocol=4),preset=4);open(f'data/{s}_s1{TAG}.xz','wb').write(z);print('ГОТОВО',s,len(d),'МБ',round(len(z)/1e6,1),'пропущено',miss[:5],len(miss),round(time.time()-t0))
