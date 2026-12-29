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
