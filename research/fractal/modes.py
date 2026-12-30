# research only: супровід S30->S45->M1->... за правилом Богдана (28.12). Бід/аск із тіків, S15.
import sys,os;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
OLD=dict(XAUUSD='XAU',NAS100='NAS',US500='SPX',GER40='DAX')
# одиниця = 15 с; час розтягнуто ×4, щоб працював той самий код сигналів
U=[2,3,4,8,12,20,40,60,120,180,240,480,960];X.STD={2,3,4,12,20,60,120,240,480,960};T0=pd.Timestamp('2026-01-01');S0=pd.Timestamp('2026-12-03')
real=lambda t:T0+(pd.DatetimeIndex(t)-T0)/4
def bars(d,sec):
    k=d.index.normalize();k=k+pd.to_timedelta(((d.index-k)//pd.Timedelta(seconds=sec))*sec,unit='s');r=d.groupby(k).agg(X.AG);return r
def one(s):
    z=np.load(f'sec/{s}_s15.npz');ix=pd.to_datetime(z['t'],unit='s').tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7)
    q=pd.DataFrame({k:z[k] for k in z.files if k!='t'},index=ix);q=q[~q.index.duplicated()].sort_index();q=q[q.index.dayofweek<5];d=q[['bo','bh','bl','bc']].set_axis(list('ohlc'),axis=1)
    try: old,_=get(OLD.get(s,s));old=old[(old.index<d.index[0])&(old.index>d.index[0]-pd.Timedelta(days=160))]
    except Exception: old=None
    B={}
    for u in U:
        b=bars(d,u*15)
        if old is not None and u>=20: b=pd.concat([bars(old,u*15),b])
        if len(b)<100: continue
        b=b[~b.index.duplicated()];b.index=T0+(b.index-T0)*4;B[u]=b
    r=X.signals(B,[u for u in B if u<=480],since=np.datetime64(T0+(d.index[0]-T0)*4));r=r[(r.blk==0)&~r.sweep.astype(bool)].copy();r['rt']=real(r.now)
    T=(d.index+pd.Timedelta(seconds=15)).values;D=pd.concat([old,d]) if old is not None else d;D=D.resample('1D').agg({'h':'max','l':'min'}).dropna();D=D[D.h>D.l];at=(D.h-D.l).rolling(10,min_periods=2).mean().shift(1).reindex(d.index.normalize()).ffill().values
    RT={sd:(lambda o:(o.rt.values,o.f.values,o.base.values))(r[r.sd==-sd].sort_values('rt')) for sd in(1,-1)};out=[];dq=DQ[DQ.s==s]
    for x in dq.itertuples():
        t=np.datetime64(x.now);j=int(np.searchsorted(T,t,side='right'));sd=x.sd
        if j>=len(T)-60: continue
        n=min(len(T),j+4*1440*10);ent=q.ao.values[j] if sd>0 else q.bo.values[j];R=sd*(ent-x.sl)
        if R<=0: continue
        hi,lo,cl,op=((sd*(q[k].values[j:n]-ent))/R for k in(('bh','bl','bc','bo') if sd>0 else('al','ah','ac','ao')));hit=np.flatnonzero(lo<=-1);st=hit[0] if len(hit) else 10**9;Tn=T[j:n];M=len(cl);loss=min(-1,op[st]) if st<M else None
        def ex(tt):
            i=np.searchsorted(Tn,tt,side='right')-1 if tt is not None else M-1;i=min(max(i,0),M-1);return loss if st<=i else cl[i]
        c=np.searchsorted(RT[sd][0],t,side='right');tt,ff,bb=(k[c:] for k in RT[sd]);g=lambda k:tt[np.flatnonzero(k)[0]] if k.any() else None;B4=max(x.base*4,4);F4=x.f*4
        rec=dict(ix=x.Index)
        for k,z in dict(S30=ff>=2,S45=ff>=3,M1=ff>=4,M3=ff>=12,M5=ff>=20,M15=ff>=60,ТФвходу=ff>=min(F4,960),ТФдна=ff>=min(B4,960),старший4=ff>=min(4*B4,960)).items(): rec[k]=ex(g(z))
        for G in(.5,1,2,3,5):
            w=np.flatnonzero(hi>=G);w=w[0] if len(w) else 10**9;rec[f'T{G}']=G if w<st else loss if st<M else cl[-1]
        w=np.flatnonzero(hi>=1);w=w[0] if len(w) else 10**9          # половина на 1R, решта по S30/ТФ дна
        for k in('S30','M5','ТФдна'): rec['½+'+k]=.5+.5*rec[k] if w<st and w<M else rec[k]
        out.append(rec)
    print(s,len(out),flush=True);return pd.DataFrame(out)
DQ=pd.read_pickle('d720.pkl')
if __name__=='__main__':
    with Pool(2) as p: m=pd.concat(p.map(one,[f[:-8] for f in os.listdir('sec')],chunksize=1),ignore_index=True)
    DQ.join(m.set_index('ix')).to_pickle('modes.pkl')
