# research only: обсяг (Oanda M1, 2008-2020) на сетапах Фрактала
import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,glob,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
BD='/home/claude/ext/financial-data/pyfinancialdata/data/currencies/oanda/'
CO=dict(AU200_AUD=3,AUD_JPY=1.8,AUD_USD=1.5,CORN_USD=18,DE10YB_EUR=1.5,EUR_JPY=1.3,EUR_USD=.8,FR40_EUR=2.5,GBP_USD=1,JP225_USD=5,NAS100_USD=2,NATGAS_USD=20,NL25_EUR=3,SOYBN_USD=12,SPX500_USD=2,SUGAR_USD=20,UK100_GBP=2,UK10YB_GBP=2,US2000_USD=3,USB02Y_USD=1.5,USB10Y_USD=1.5,USD_CAD=1.3,WHEAT_USD=15,WTICO_USD=6,XAU_USD=2.5)
EN=[5,10,15,20,30,45,60];m5=np.timedelta64(5,'m')
def one(s):
    d=pd.concat([pd.read_csv(f,usecols=['time','open','high','low','close','volume']) for y in range(2007,2021) for f in glob.glob(f'{BD}{s}/{y}/*.csv')]);d.index=pd.to_datetime(d.time);d=d.drop(columns='time');d.columns=['o','h','l','c','v']
    d.index=d.index.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7);d=d[~d.index.duplicated()].sort_index();d=d[d.index.dayofweek<5]
    r=d.c.diff();d['up']=np.where(d.c>d.o,d.v,0.);d['dn']=np.where(d.c<d.o,d.v,0.);d['pv']=(d.h+d.l+d.c)/3*d.v
    b=d.resample('5min').agg(dict(o='first',h='max',l='min',c='last',v='sum',up='sum',dn='sum',pv='sum')).dropna(subset=['o']);p=b[['o','h','l','c']]
    B={m:(p if m==5 else X.res(p,m)) for m in(5,10,15,20,30,45,60,120,180,240,360,1440)};q=X.signals(B,EN);q=q[q.blk==0].copy()
    slot=b.index.hour*12+b.index.minute//5;av=b.v.groupby(slot).transform(lambda x:x.shift(1).rolling(20,min_periods=8).mean());rel=(b.v/av).clip(upper=30).values
    T=b.index.values.astype('datetime64[ns]')+m5;H,L,C,O=(b[k].values for k in'hlco');V,A=b.v.values,av.values;UP,DN,PV=b.up.values,b.dn.values,b.pv.values;cv=np.r_[0,np.cumsum(V)];ca=np.r_[0,np.cumsum(np.nan_to_num(A))];cd=np.r_[0,np.cumsum(UP-DN)];cp=np.r_[0,np.cumsum(PV)]
    D=p.resample('1D').agg({'h':'max','l':'min'}).dropna();at=(D.h-D.l).rolling(14).mean().shift(1).reindex(b.index.normalize()).values;dst=np.searchsorted(b.index.values,b.index.normalize().values)
    rl=lambda a,z:(cv[z]-cv[a])/max(ca[z]-ca[a],1e-9);I=10**9;R=[]
    for x in q.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));sd=x.sd;e=sd*x.e;r=e-sd*x.sl;nb=x.f//5
        if j<6000 or j>len(C)-60 or r<=0 or not at[j-1]>0: continue
        a=max(j-60*nb,0);lo=(L if sd>0 else -H);z=np.flatnonzero(lo[a:j]<=e-r+.12*r);k=a+z[-1] if len(z) else j-1   # дно
        if ca[j]-ca[max(j-48,0)]<=0: continue
        hi=(H if sd>0 else -L);t0=a+int(np.argmax(hi[a:k+1]))
        f=[rl(max(k-nb,0),k+1),rl(max(j-nb,0),j),rl(t0,k+1),rl(k+1,j) if j>k+1 else np.nan,rl(max(j-288,0),j)]
        rg=max(hi[max(k-nb,0):k+1].max()-lo[max(k-nb,0):k+1].min(),1e-12)/at[j-1];f.append(np.log(max(f[0],.01)/rg))
        dl=lambda a_,z_:sd*(cd[z_]-cd[a_])/max(cv[z_]-cv[a_],1)
        f+=[dl(t0,k+1),dl(k+1,j) if j>k+1 else np.nan,dl(max(j-nb,0),j),dl(max(j-12,0),j),dl(max(j-48,0),j),dl(max(j-288,0),j)]
        # дивергенція дельти: ціна зробила новий мін відносно попереднього (4-24 год тому), а кумулятивна дельта ні
        w0,w1=max(k-288,0),max(k-24,1);pk=w0+int(np.argmin(lo[w0:w1]));f+=[float(lo[k]<lo[pk] and sd*(cd[k+1]-cd[pk+1])>0),sd*(cd[k+1]-cd[pk+1])/max(cv[k+1]-cv[pk+1],1),rl(max(k-nb,0),k+1)/max(rl(max(pk-nb,0),pk+1),1e-9)]
        s0=dst[j-1];vw=(cp[j]-cp[s0])/max(cv[j]-cv[s0],1);w5=(cp[j]-cp[j-1440 if j>1440 else 0])/max(cv[j]-cv[j-1440 if j>1440 else 0],1)
        f+=[(e-sd*vw)/at[j-1],(e-sd*w5)/at[j-1],r/at[j-1],(hi[t0]-lo[k])/at[j-1]]
        n=min(j+2000,len(C));u=(hi[j:n]-e)/r;v=(lo[j:n]-e)/r;st=np.flatnonzero(v<=-1);st=st[0] if len(st) else I;g=[]
        for tg in(1,3,5): w=np.flatnonzero(u>=tg);w=w[0] if len(w) else I;g.append(tg if w<st else -1. if st<I else sd*(C[n-1]-sd*e)/r)
        R.append((s,x.f,x.now,sd,x.e,x.sl,CO[s]*1e-4*x.e/r,*f,*g,u[:min(st,len(u))].max() if st else 0.))
    return pd.DataFrame(R,columns=['s','f','now','sd','e','sl','cs']+F+['r1','g3','g5','peak'])
F=['об_дно','об_закріп','об_падіння','об_відскок','об_доба','зусилля_результат','дельта_падіння','дельта_відскок','дельта_закріп','дельта_1г','дельта_4г','дельта_доба','дивер','дивер_сила','об_дно_проти_мин','від_vwap_дня','від_vwap_5д','стоп','пролив']
if __name__=='__main__':
    out=[]
    with Pool(2) as p:
        for z in p.imap_unordered(one,list(CO)): out.append(z);print(z.s.iloc[0] if len(z) else '-',len(z),flush=True)
    pd.concat(out).sort_values('now').reset_index(drop=True).to_pickle('volx.pkl')
