"""Дослідження: реальні покупки/продажі з відкритого архіву Binance (без акаунта). До бота не під'єднано."""
import io,re,sys,time,zipfile,requests,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
S=requests.Session();B='https://s3-ap-northeast-1.amazonaws.com/data.binance.vision';D='https://data.binance.vision/'
def ls(p,delim=True):
    out=[];m=''
    while True:
        r=S.get(B,params={'prefix':p,'marker':m,**({'delimiter':'/'} if delim else {})},timeout=40).text
        x=re.findall(r'<Prefix>([^<]+)</Prefix>',r)[1:] if delim else re.findall(r'<Key>([^<]+)</Key>',r)
        out+=x
        if '<IsTruncated>true' not in r or not x: return out
        n=re.search(r'<NextMarker>([^<]+)',r);m=n[1] if n else x[-1]
def rd(k):
    for i in range(4):
        try:
            r=S.get(D+k,timeout=60)
            if r.status_code==404: return None
            z=zipfile.ZipFile(io.BytesIO(r.content));return pd.read_csv(z.open(z.namelist()[0]),header=None,dtype=str)
        except Exception: time.sleep(2*i+1)
if sys.argv[1]=='probe':
    um=[x.split('/')[-2] for x in ls('data/futures/um/monthly/klines/')];ud=[x.split('/')[-2] for x in ls('data/futures/um/daily/klines/')];sp=[x.split('/')[-2] for x in ls('data/spot/monthly/klines/')]
    pat=r'^(XAU|XAG|PAXG|XAUT|QQQ|SPY|SPX|NAS|NDX|US500|US100|USTEC|DAX|EWG|EUR|GBP|AUD|NZD|CAD|TSLA|NVDA|MSTR|IWM|DIA|CL|EWJ|AAPL|AMZN|META|GOOGL)'
    print('UM',len(um),len(ud),'SPOT',len(sp))
    for n,L,p in(('um',sorted(set(um)|set(ud)),'data/futures/um/daily/klines/'),('spot',sp,'data/spot/daily/klines/')):
        for s in L:
            if re.match(pat,s):
                k=[x for x in ls(f'{p}{s}/1m/',False) if x.endswith('.zip')]
                if not k: continue
                d=rd(k[-1]);d=d[pd.to_numeric(d[0],errors='coerce').notna()].astype(float) if d is not None else None
                print('SYM',n,s,len(k),k[0][-14:-4],k[-1][-14:-4],'млн$ за день',round(d[7].sum()/1e6,2) if d is not None else '', 'угод',int(d[8].sum()) if d is not None else '',flush=True)
if sys.argv[1]=='get':
    s=sys.argv[2];a=pd.Timestamp(sys.argv[3]);import os;os.makedirs('data',exist_ok=True)
    days=[d.strftime('%Y-%m-%d') for d in pd.date_range(a,'2026-12-28')]
    def num(d,c): d=d[pd.to_numeric(d[c],errors='coerce').notna()];return d.apply(pd.to_numeric,errors='coerce')
    with ThreadPoolExecutor(12) as p:
        K=[num(x,1) for x in p.map(lambda d:rd(f'data/futures/um/daily/klines/{s}/1m/{s}-1m-{d}.zip'),days) if x is not None]
        M=[x[x[2]!='sum_open_interest'] for x in p.map(lambda d:rd(f'data/futures/um/daily/metrics/{s}/{s}-metrics-{d}.zip'),days) if x is not None]
        E=[x[x[1].str.contains(r'\d',na=False)&(x[0]!='timestamp')] for x in p.map(lambda d:rd(f'data/futures/um/daily/bookDepth/{s}/{s}-bookDepth-{d}.zip'),days) if x is not None]
    k=pd.concat(K);o=pd.DataFrame({'t':k[0].astype('int64')//1000,'o':k[1],'h':k[2],'l':k[3],'c':k[4],'v':k[7],'n':k[8],'b':k[10]}).drop_duplicates('t').sort_values('t')
    print('ГОТОВО',s,len(o),pd.to_datetime(o.t.iloc[0],unit='s'),'metrics',len(M),'depth',len(E))
    r={c:o[c].to_numpy('int64' if c=='t' else 'float64' if c in'ohlc' else 'float32') for c in o}
    if M:
        m=pd.concat(M);print(m.head(2).to_string());mt=pd.to_datetime(m[0]);r['mt']=(mt.astype('int64')//10**9 if str(mt.dtype)=='datetime64[ns]' else mt.astype('datetime64[s]').astype('int64')).to_numpy()
        for i,nm in((2,'oi'),(4,'topacc'),(5,'toppos'),(6,'crowd'),(7,'taker')): r['m_'+nm]=pd.to_numeric(m[i],errors='coerce').to_numpy('float32')
    if E:
        e=pd.concat(E);print(e.head(3).to_string());e=e.assign(t=pd.to_datetime(e[0]).dt.floor('1min'),p=pd.to_numeric(e[1]),n=pd.to_numeric(e[3]));e=e[e.p.abs()<=1];g=e.groupby(['t','p']).n.last().unstack()
        r['dt']=g.index.astype('datetime64[s]').astype('int64').to_numpy()
        for c in g: r[f'd_{c:g}']=g[c].to_numpy('float32')
    np.savez_compressed(f'data/{s}.npz',**r)
