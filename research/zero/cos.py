# «КОСМОСИ»: багато входів на M15, короткий стоп, довге тримання. Без WaveTrend. Рахуємо з витратами і свопом
import numpy as np,pandas as pd,pickle,ctypes as ct,sys,warnings;warnings.filterwarnings('ignore')
from mods import RT,FL,FS,G,FF
from multiprocessing import Pool
lib=ct.CDLL('./sim.so');A=lambda t:np.ctypeslib.ndpointer(dtype=t,flags='C')
lib.sim.argtypes=[ct.c_int]+[A(np.float64)]*5+[ct.c_int,A(np.int32),A(np.float64),ct.c_double,ct.c_double,ct.c_int,ct.c_double,ct.c_int,A(np.float64),A(np.int32),A(np.float64)]
def sim(X,K,SL,ta=2,be=0,maxb=96*15,T=0,mo=0,tr=None):
    m=len(K);ex=np.empty(m);xi=np.empty(m,'i4');pk=np.empty(m);C=lambda a:np.ascontiguousarray(a,dtype='f8');lib.sim(len(X['o']),C(X['o']),C(X['h']),C(X['l']),C(X['c']),C(tr),m,np.ascontiguousarray(K,dtype='i4'),C(SL),ta,be,maxb,T,mo,ex,xi,pk);return ex,xi,pk
roll=lambda x,n,f:getattr(pd.Series(x).rolling(n,min_periods=max(2,n//2)),f)().values
ema=lambda x,n:pd.Series(x).ewm(span=n,adjust=False).mean().values
def prep(d,sd):
    o,h,l,c=(d[k].values for k in'ohlc')
    if sd<0:o,h,l,c=-o,-l,-h,-c
    X=dict(o=o,h=h,l=l,c=c);tr=np.maximum(h-l,np.maximum(np.abs(h-np.r_[c[0],c[:-1]]),np.abs(l-np.r_[c[0],c[:-1]])));X['atr']=ema(tr,96);X['day']=X['atr']*np.sqrt(92)
    for n in(96,480,1920,9600): X[f'e{n}']=ema(c,n)
    for n in(4,8,16,64,96,192,480): X[f'lo{n}']=roll(l,n,'min');X[f'hi{n}']=np.r_[np.nan,roll(h,n,'max')[:-1]]
    return X
def entries(X,ny):
    o,h,l,c,a=(X[k] for k in('o','h','l','c','atr'));pc=np.r_[c[0],c[:-1]];ph=np.r_[h[0],h[:-1]];E={}
    up1=(X['e96']>X['e480']);up2=(c>X['e1920'])&(X['e480']>X['e1920']);up3=c>X['e9600'];dip=X['hi192']-c
    turn=(c>ph)&(c>o)
    E['пробій 16г']=(c>X['hi64'])&(pc<=X['hi64'])
    E['пробій 2 дні']=(c>X['hi192'])&(pc<=X['hi192'])
    E['пробій 5 днів']=(c>X['hi480'])&(pc<=X['hi480'])
    rng=roll(h,16,'max')-roll(l,16,'min');E['пробій тісняви']=(c>X['hi16'])&(np.r_[np.nan,rng[:-1]]<2.5*a)
    E['відкат 1–2 ATR і розворот']=turn&(X['hi96']-X['lo8']>4*a)&(l<=X['lo8']+.0*a)|turn&(X['hi96']-X['lo4']>4*a)&(X['lo4']<=X['lo16'])
    E['глибокий відкат і розворот']=turn&(X['hi192']-X['lo4']>8*a)&(X['lo4']<=X['lo64'])
    E['свіп дна 16г']=(l<np.r_[np.nan,X['lo64'][:-1]])&(c>np.r_[np.nan,X['lo64'][:-1]])
    E['імпульсна свічка']=(c-o>2.2*a)&(c>h-.2*(h-l))
    return E,{'будь-де':np.ones(len(c),bool),'тренд 5д':up1&(c>X['e480']),'тренд 20д':up2,'вище 100д':up3,'20д і 100д':up2&up3}
def one(a):
    s,F=a;d=pickle.load(open('b15.pkl','rb'))[s];t=d.index.values.astype('datetime64[s]').astype('int64');out=[]
    dayi=np.minimum(np.searchsorted(FL.index.values,d.index.values),len(FL)-1)
    for sd in(1,-1):
        X=prep(d,sd);E,fl=entries(X,d.ny);fin=((FL if sd>0 else FS)[s].values)[dayi]
        for en,e in E.items():
            for fn,f in fl.items():
                K=np.flatnonzero(e&f);K=K[(K>9600)&(K<len(d)-3)]
                if not len(K): continue
                SL=np.minimum(X['lo4'][K],X['c'][K]-1.0*X['atr'][K])-.1*X['atr'][K]
                en0=X['o'][K+1];R=en0-SL;co=RT[s]*np.abs(en0)/R;ok=(R>0)&(co<=.15);K,SL,en0,R,co=K[ok],SL[ok],en0[ok],R[ok],co[ok]
                for xn,(tr,ta,be) in F.items():
                    ex,xi,pk=sim(X,K,SL,ta,be,96*20,0,3,X[tr]);g=xi>0
                    r=(ex[g]-en0[g])/R[g]-co[g]-(t[xi[g]]-t[K[g]])/86400/365*fin[K[g]]*np.abs(en0[g])/R[g]
                    out.append(pd.DataFrame(dict(s=s,sd=sd,e=en,f=fn,x=xn,t0=t[K[g]+1],t1=t[xi[g]],r=r.astype('f4'),pk=pk[g].astype('f4'))))
    return pd.concat(out)
XS={'трейл 16г з 2R':('lo64',2,0),'трейл 2д з 3R':('lo192',3,2),'трейл 5д з 3R':('lo480',3,2)}
def summ(d,by,lock=True):
    d=d[d.t0<pd.Timestamp('2022-01-01').timestamp()] if lock else d;cut=pd.Timestamp('2018-01-01').timestamp();R=[]
    for k,x in d.groupby(by):
        r=list(k if isinstance(k,tuple) else (k,))
        for y in(x[x.t0<cut],x[x.t0>=cut]):
            v=y.r.values
            if len(v)<30: r+=[len(v),0,0,0,0,0];continue
            w=pd.Series(v).groupby(y.t0.values//604800).sum();r+=[len(v),v.mean(),v[v>0].sum()/-v[v<0].sum(),(v>0).mean(),(v>=10).mean(),v.sum()/np.sqrt((w**2).sum())]
        R.append(r)
    return pd.DataFrame(R,columns=(by if isinstance(by,list) else [by])+'n R PF WR k10 t n2 R2 PF2 WR2 k2 t2'.split())
if __name__=='__main__':
    SS=[s for s in pickle.load(open('b15.pkl','rb'))]
    with Pool(2,maxtasksperchild=1) as p: d=pd.concat(p.map(one,[(s,XS) for s in SS],chunksize=1),ignore_index=True)
    d['g']=d.s.map(G);d.to_pickle('cos1.pkl');pd.set_option('display.width',260,'display.max_rows',200);print(len(d))
    for g in('idx','com','cry','fx'):
        for sd in(1,-1):
            q=summ(d[(d.g==g)&(d.sd==sd)],['e','f','x']);q['m']=q[['t','t2']].min(axis=1);print('\n###',g,'лонг' if sd>0 else 'шорт','варіантів',len(q),'плюс в обох',((q.R>0)&(q.R2>0)).sum());print(q.sort_values('m',ascending=False).head(9).round(2).to_string(index=False))
