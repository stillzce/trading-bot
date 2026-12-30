# МУЛЬТИСТРАТЕГІЯ: усі входи (перші + добори), різні виходи й стопи. mode dec = S15 bid/ask, aut = M1 (вер–лис) + типовий спред
import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,pickle,time,lad as LD,fractal as X,t5,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
MKX=['EURUSD','GBPUSD','XAUUSD','AUDUSD','NZDUSD','USDCAD','NAS100','US500','GER40'];CM={'XAUUSD':.06,'NAS100':0,'US500':0,'GER40':0};AL={'NAS100':'QQQ','US500':'SPY'}
def minute(s):
    if s in('AUDUSD','NZDUSD','USDCAD','GER40'):
        z=np.load(f'/home/claude/rs2/data/{s}_m1.npz');d=pd.DataFrame({c:z[c] for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t']*60,unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();return d[(d.index.dayofweek<5)&(d.o>0)]
    k=pd.read_pickle('t5_new.pkl');k=k[k.s==AL.get(s,s)];kk=[a for a in k.k.unique() if a!='sec'][0];return t5.mkt(kk,AL.get(s,s))[0]
MK=['BTC','ETH','SOL','PAXG','XAG','CL','SPY','QQQ','EWJ','IWM','TSLA','AMZN','MSTR','NVDA','GOOGL','META','AAPL']
def secs(ix): return ix.values.astype('datetime64[s]').astype('int64')
SD=None
def load(s,mode):
    z=np.load(f'/home/claude/rf2/data/{s}USDT.npz');t=z['t'];t=t//(1000 if t[-1]>1e11 else 1);d=pd.DataFrame({c:z[c].astype(float) for c in'ohlc'},index=pd.to_datetime(t,unit='s').tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7))
    d=d[~d.index.duplicated()].sort_index();d=d[(d.index<'2026-09-04')&(d.index.dayofweek<5)&(d.o>0)]
    q=pd.read_pickle('sd2.pkl');q=q[q.s==s];sp=float((q.c*q.R/q.e).median())*d.c.values;D=pd.DataFrame({'b'+c:d[c].values for c in'ohlc'},index=secs(d.index))
    for c in'ohlc': D['a'+c]=D['b'+c]+sp
    return D,60
def _old(s,mode):
    D,_=LD.load(s,'s15');spm=float(np.nanmedian(D.ac-D.bc));pxm=float(np.nanmedian(D.bc));t=D.index.values
    if mode=='dec':
        n=secs((pd.to_datetime(t,unit='s').tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)+pd.Timedelta(hours=7)));D=D.copy();D.index=n;return D[~D.index.duplicated()],15
    d=minute(s);d=d[(d.index>='2026-08-20')&(d.index<'2026-12-01')];sp=spm/pxm*d.c.values if s in AL else spm;D=pd.DataFrame({'b'+c:d[c].values for c in'ohlc'},index=secs(d.index))
    for c in'ohlc': D['a'+c]=D['b'+c]+sp
    return D,60
def bars(D,m):
    n=D.index.values;k=n//m;i=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]);j=np.r_[i[1:]-1,len(D)-1]
    return pd.DataFrame({'o':D.bo.values[i],'h':np.maximum.reduceat(D.bh.values,i),'l':np.minimum.reduceat(D.bl.values,i),'c':D.bc.values[j]},index=k[i]*m)
def full(D,base):
    S=[m for m in(15,30,45,60,120,180,300,600,900,1800,3600,7200,14400) if m>=base and m%base==0];X.STD={m//base for m in S};b0=D.index.values[0]//86400*86400;x=60//base;O=pd.Timestamp('2026-01-01');B={}
    for m in S: b=bars(D,m);b.index=O+pd.to_timedelta((b.index.values-b0)*x,unit='s');B[m//base]=b
    r=X.signals(B,[m//base for m in S if 30<=m<=900]);r['u']=((r.now-O).dt.total_seconds()/x+b0).astype('int64');r['f']*=base;r['base']*=base;r['blk']*=base;r['sweep']=r.sweep.astype(bool);return r
EV=[30,45,60,120,300,600,900]
def one(a):
    s,mode=a;D,base=load(s,mode);n=D.index.values;ev=[m for m in EV if m>=base]
    LD.SEC=ev;W=D[['bo','bh','bl','bc']];R0=LD.opp(D,base)
    F=full(D,base);V=F[(F.blk==0)&~F.sweep]
    if mode=='dec': q=pd.read_pickle('d720.pkl');q=q[q.s==s]
    else: q=pd.read_pickle('sd2.pkl');q=q[(q.s==s)&(q.now<'2026-08-31')]
    core=pd.DataFrame({'u':secs(pd.DatetimeIndex(q.now)),'sd':q.sd.values,'sl':q.sl.values,'f':q.f.values*60,'base':q.base.values*60,'knife':((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values,'core':1})
    ad=V.sort_values('f').drop_duplicates(['u','sd'],keep='last')[['u','sd','sl','f','base']].assign(core=0,knife=False);ad=ad[ad.u>=core.u.min()-3600]
    T=pd.concat([core,ad]).sort_values(['u','core'],ascending=[True,False]).drop_duplicates(['u','sd'])
    # старші ТФ
    WT={}
    for m in(60,300,900,3600):
        b=bars(D,m);w=X.wt(b);e=b.index.values+m;at=np.maximum(np.searchsorted(e,n,side='right')-1,0);w5=pd.Series(w).rolling(5,min_periods=1);WT[m]=(w[at],w5.max().values[at],w5.min().values[at])
        if m in(300,900): lo=pd.Series(b.l.values);hi=pd.Series(b.h.values);WT['tr',m]=(lo.rolling(6,min_periods=1).min().values[at],hi.rolling(6,min_periods=1).max().values[at],pd.Series(b.c.values).ewm(span=20,adjust=False).mean().values[at])
    rows=[];evs=[];st_live=[];tid=0
    for r in T.itertuples():
        g=r.sd;j=np.searchsorted(n,r.u);j2=np.searchsorted(n,r.u+3*86400)
        if j2-j<8: continue
        e=D.ao.values[j] if g>0 else D.bo.values[j];R=g*(e-r.sl)
        if R<=0: continue
        spr=(D.ao.values[j]-D.bo.values[j])/R;co=0.
        if spr+co>.2: continue
        h,l,c=((g*(D[k].values[j:j2]-e)/R) for k in(('bh','bl','bc') if g>0 else('al','ah','ac')));tt=n[j:j2]-n[j];p=np.maximum.accumulate(h);z=np.flatnonzero(l<=-1);k0=z[0] if len(z) else 10**9
        # жива угода в той самий бік
        lv=[(q_['p'][x],q_['c'][x]) for q_ in st_live if q_['g']==g and 0<r.u-q_['u']<86400 for x in[np.searchsorted(q_['t'],r.u-q_['u'])-1] if 0<=x<len(q_['c']) and x<q_['k0']]
        an=[1 for q_ in st_live if q_['g']==-g and 0<r.u-q_['u']<86400 for x in[np.searchsorted(q_['t'],r.u-q_['u'])-1] if 0<=x<len(q_['c']) and x<q_['k0'] and q_['p'][x]>=1]
        st_live=[q_ for q_ in st_live if r.u-q_['u']<86400];st_live.append(dict(u=r.u,g=g,t=tt,p=p,c=c,k0=k0,core=r.core))
        # події
        E=[]
        for m in ev:
            v=R0[m,g][0];v=v[(v>r.u)&(v<=n[j2-1])];k=np.searchsorted(n[j:j2],v);E+=[(x,m,0,0) for x in k]
        o=F[(F.sd==-g)&(F.u>r.u)&(F.u<=n[j2-1])];k=np.searchsorted(n[j:j2],o.u.values);E+=[(x,f,1 if b==0 and not sw else 2,bb) for x,f,b,sw,bb in zip(k,o.f,o.blk,o.sweep,o.base)]
        E=pd.DataFrame(E,columns='k m typ base'.split());E=E[(E.k<len(c))&(E.k<=min(k0,len(c)-1))].sort_values('k')
        kk=E.k.values.astype(int);J=j+kk;E['tid']=tid;E['pk']=p[kk];E['cur']=c[kk];E['tm']=tt[kk]
        for m in(60,300,900,3600):
            w,mx,mn=WT[m];E[f'w{m}']=g*w[J];E[f'hot{m}']=mx[J] if g>0 else -mn[J]
        for m in(300,900): L,H,M=WT['tr',m];E[f'ab{m}']=g*(D.bc.values[J]-M[J])/R
        evs.append(E)
        # стопи: шлях у R
        A={}
        own=V[(V.sd==g)&(V.u>r.u)&(V.u<=n[j2-1])]
        for nm,fm in(('own30',30),('own60',60),('own300',300)):
            y=np.full(len(c),-1.);x=own[own.f>=fm]
            for u,sl in zip(x.u,x.sl):
                q_=np.searchsorted(tt,u-n[j]);
                if q_<len(y): y[q_:]=np.maximum(y[q_:],g*(sl-e)/R)
            A[nm]=y
        for m in(300,900): L,H,M=WT['tr',m];y=(g*((L if g>0 else H)[j:j2]-e)/R);A[f'sw{m}']=np.r_[-1,y[:-1]]
        rows.append(dict(tid=tid,s=s,u=r.u,sd=g,f=r.f,base=r.base,core=r.core,knife=r.knife,spr=spr,co=co,k0=k0,end=len(c)-1,last=c[-1],peak=p[min(k0,len(c)-1)],lp=max([a for a,_ in lv],default=-1),lc=max([b for _,b in lv],default=-9),opp=len(an),**{f'e{m}':g*WT[m][0][j-1] for m in(60,300,900,3600)},**{f'x{m}':(-WT[m][2][j-1] if g>0 else WT[m][1][j-1]) for m in(300,900,3600)},h=h.astype('f4'),l=l.astype('f4'),c=c.astype('f4'),p=p.astype('f4'),tt=tt.astype('i4'),**{k:v.astype('f4') for k,v in A.items()}));tid+=1
    return s,rows,pd.concat(evs,ignore_index=True)
if __name__=='__main__':
    for mode in sys.argv[1:]:
        t0=time.time()
        with Pool(2,maxtasksperchild=1) as p:
            for s,r,e in p.imap_unordered(one,[(s,mode) for s in MK]): pickle.dump((r,e),open(f'ms_{mode}_{s}.pkl','wb'),protocol=4);print(mode,s,len(r),sum(x['core'] for x in r),len(e),round(time.time()-t0),flush=True)
