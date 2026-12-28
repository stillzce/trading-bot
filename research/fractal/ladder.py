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
    opp={sd:r[r.sd==-sd].sort_values('rt') for sd in(1,-1)};last={};nid=0;out=[]
    RT={sd:(o.rt.values,o.f.values,o.base.values) for sd,o in opp.items()}
    for x in r[r.f>=4].sort_values(['now','f']).itertuples():
        t=np.datetime64(x.rt);j=int(np.searchsorted(T,t,side='right'));R=abs(x.e-x.sl)
        if x.rt<S0 or j>=len(T)-240 or R<=0 or not at[j-1]>0: continue
        m=False
        for w in reversed(last.get(x.sd,[])):
            if t-w[1]>np.timedelta64(48,'h'): break
            if abs(x.sl-w[0])<=.03*at[j-1]: m=True;break
        last.setdefault(x.sd,[]).append((x.sl,t))
        if m: continue
        n=min(len(T),j+4*1440*10);sd=x.sd;v=q
        if sd>0: ent=q.ac.values[j-1];hi,lo,cl,op=(q[k].values[j:n]-ent for k in('bh','bl','bc','bo'));sl=x.sl-ent
        else: ent=q.bc.values[j-1];hi,lo,cl,op=(ent-q[k].values[j:n] for k in('al','ah','ac','ao'));sl=ent-x.sl
        hit=np.flatnonzero(lo<=sl);st=hit[0] if len(hit) else 10**9;Tn=T[j:n];M=len(cl);loss=min(sl,op[st])/R if st<M else None
        def ex(tt):   # вихід за часом tt (закриття свічки)
            i=np.searchsorted(Tn,tt,side='right')-1 if tt is not None else M-1;i=min(max(i,0),M-1)
            return (loss if st<=i else cl[i]/R),min(i,st)
        a=np.searchsorted(RT[sd][0],t,side='right');tt,ff,bb=(k[a:] for k in RT[sd]);g=lambda k:tt[np.flatnonzero(k)[0]] if k.any() else None
        rec=dict(s=s,f=x.f/4,rt=x.rt,sd=sd,e=ent,sl=x.sl,cs=float((q.ac-q.bc).values[j-1]/R),pk=float(max(hi[:min(st,M)].max(),0)/R) if st else 0.)
        rules=dict(S30=(ff>=2),S45=(ff>=3),M1=(ff>=4),M3=(ff>=12),M5=(ff>=20),L_S30=(ff>=bb),L_M1=(ff>=4)&(ff>=bb),L_M3=(ff>=12)&(ff>=bb),L_ent=(ff>=min(x.f,960))&(ff>=bb),L_base=(ff>=x.base))
        for k,c in rules.items(): rec[k],i=ex(g(c));rec['h_'+k]=i/240
        for G in(1,3,5,10):
            w=np.flatnonzero(hi>=G*R);w=w[0] if len(w) else 10**9;rec[f'T{G}']=G if w<st else loss if st<M else cl[-1]/R
        out.append(rec)
    return pd.DataFrame(out)
if __name__=='__main__':
    SS=[f[:-8] for f in os.listdir('sec')]
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    q.to_pickle('ladder.pkl');exec(open('ladder_rep.py').read())
