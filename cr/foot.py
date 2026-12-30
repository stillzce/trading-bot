"""Дослідження: футпринт (обсяг покупок/продажів на кожній ціні) з відкритого архіву угод Binance, без акаунта. До бота не під'єднано."""
import io,sys,time,os,zipfile,requests,lzma,pickle,numpy as np,pandas as pd
from multiprocessing import Pool
s=sys.argv[1];D='https://data.binance.vision/data/futures/um/daily/aggTrades/'
def day(d):
    r=None
    for i in range(5):
        try:
            r=requests.get(f'{D}{s}/{s}-aggTrades-{d}.zip',timeout=120)
            if r.status_code==404: return None
            z=zipfile.ZipFile(io.BytesIO(r.content));break
        except Exception: time.sleep(2*i+1)
    else: return ('ЗБІЙ',d)
    n=z.namelist()[0];hd=not z.open(n).read(1).isdigit()
    x=pd.read_csv(z.open(n),header=0 if hd else None,usecols=[1,2,5,6]);x.columns=['p','q','t','m'];x=x[x.p>0]
    m=(x.t.values//60000).astype('int64');b=np.floor((np.log(x.p.values)+12)/2e-4).astype('int64');u=(x.p*x.q).values;sl=x.m.astype(str).str.lower().eq('true').values   # maker=покупець → продаж по ринку
    k=(m<<20)|b;o=np.argsort(k,kind='stable');k,uu,ss=k[o],u[o],sl[o];i=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]])
    buy=np.add.reduceat(np.where(ss,0,uu),i);sel=np.add.reduceat(np.where(ss,uu,0),i);kk=k[i]
    g=pd.DataFrame({'m':m,'u':u,'s':sl});q=np.quantile(u,[.99,.999]);j=np.flatnonzero(u>=q[0])                                    # великі угоди дня: час (мс), ціна, розмір, бік
    return kk>>20,kk&((1<<20)-1),buy.astype('float32'),sel.astype('float32'),x.t.values[j],x.p.values[j].astype('float64'),np.where(sl[j],-u[j],u[j]).astype('float32'),q,len(u)
if __name__=='__main__':
    days=[d.strftime('%Y-%m-%d') for d in pd.date_range(sys.argv[2],sys.argv[3])]
    with Pool(4) as p: R=[r for r in p.imap(day,days,chunksize=2) if r is not None]
    bad=[r[1] for r in R if isinstance(r[0],str)];R=[r for r in R if not isinstance(r[0],str)]
    rnd=lambda a:np.where(a>0,np.round(a/10**(np.floor(np.log10(np.maximum(a,1e-9)))-2))*10**(np.floor(np.log10(np.maximum(a,1e-9)))-2),0).astype('float32')
    C=lambda i:np.concatenate([r[i] for r in R]);m=C(0);o=dict(dm=np.diff(m,prepend=0).astype('int32'),b=C(1).astype('int32'),buy=rnd(C(2)),sel=rnd(C(3)),bt=C(4),bp=C(5),bu=C(6),q=np.array([r[7] for r in R]),n=np.array([r[8] for r in R]),d0=np.array([r[0][0] for r in R]))
    z=lzma.compress(pickle.dumps(o,protocol=4),preset=3);os.makedirs('foot',exist_ok=True);P=90_000_000
    for i in range(0,len(z),P): open(f'foot/{s}.{i//P}','wb').write(z[i:i+P])
    print('ГОТОВО',s,'днів',len(R),'збоїв',bad,'рядків',len(m),'МБ',round(len(z)/1e6,1),'угод на день',int(np.median(o['n'])),'99% угода $',o['q'][:,0].mean().round())
