# research only: логіка Богдана ланцюжком: структура HTF -> зона (FVG/OB/ліквідність) -> найстарше дно -> вхід на будь-якому ТФ
import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
MS=[5,10,15,20,30,45,60,120,180,240,360,1440];EN=[5,10,15,20,30,45,60,120,240];HT=[30,60,240,1440];SS=list(pd.read_pickle('htf.pkl').s.unique());m5=np.timedelta64(5,'m');I=10**9
def htf(b,m,sd,Q):   # Q: [(tb,S,e,A)] за зростанням tb; повертає ознаки
    o,h,l,c=((b[k].values.astype(float) for k in'ohlc') if sd>0 else (-b.o.values.astype(float),-b.l.values.astype(float),-b.h.values.astype(float),-b.c.values.astype(float)));E=b.index.values.astype('datetime64[ns]')+np.timedelta64(m,'m');K=np.searchsorted(E,np.array([q[0] for q in Q],'datetime64[ns]'),side='right')
    o,h,l,c=map(np.ndarray.tolist,map(np.asarray,(o,h,l,c)));n=len(c);tr=0;age=999;kind=0;SH=None;SL=None;shi=0;fv=[];ob=[];lq=[];lastH=lastL=None;out=[];p=0;nq=len(Q)
    for i in range(n+1):
        while p<nq and K[p]==i:
            _,S,e,A=Q[p];ez=.02*A;f=[z for z in fv if z[0]-ez<=S<=z[1]];g=[z for z in ob if z[0]-ez<=S<=z[1]];k=[z for z in lq if S<z<e]
            out.append((tr,kind,age,len(f)>0,any(not z[2] for z in f),len(g)>0,any(not z[2] for z in g),len(k),(S-lastL)/(lastH-lastL) if lastH is not None and lastL is not None and lastH>lastL else np.nan));p+=1
        if i==n or p==nq: break
        if i<4: continue
        li,ci=l[i],c[i]
        if fv: fv=[z for z in fv if ci>=z[0]]
        if ob: ob=[z for z in ob if ci>=z[0]]
        for z in fv:
            if li<=z[1]: z[2]=True
        for z in ob:
            if li<=z[1]: z[2]=True
        if lq: lq=[z for z in lq if li>=z]
        age+=1
        if h[i-2]>max(h[i-4],h[i-3],h[i-1],h[i]): SH=lastH=h[i-2];shi=i-2
        if l[i-2]<min(l[i-4],l[i-3],l[i-1],l[i]): SL=lastL=l[i-2];lq.append(SL);lq=lq[-60:]
        if SH is not None and ci>SH:
            kind=2 if tr<0 else 1;tr=1;age=0;SH=None;a=max(shi,i-60);j=a+min(range(i-a+1),key=lambda x:l[a+x])
            r=next((x for x in range(min(j+1,i),max(j-6,0),-1) if c[x]<o[x]),None)
            if r is not None: ob.append([l[r],h[r],False]);ob=ob[-40:]
        elif SL is not None and ci<SL: kind=2 if tr>0 else 1;tr=-1;age=0;SL=None
        if li>h[i-2]: fv.append([h[i-2],li,False]);fv=fv[-60:]
    while len(out)<nq: out.append((0,0,999,False,False,False,False,0,np.nan))
    return out
def one(s):
    d,co=get(s);B={m:(d if m==5 else X.res(d,m)) for m in MS};r=X.signals(B,EN);r=r[(r.blk==0)&~r.sweep.astype(bool)].sort_values(['now','f']).reset_index(drop=True);T=d.index.values.astype('datetime64[ns]')+m5;H,L,C,O=(d[k].values for k in'hlco');D=d.resample('1D').agg({'h':'max','l':'min'}).dropna();at=(D.h-D.l).rolling(14).mean().shift(1).reindex(d.index.normalize()).ffill().values
    R=[];swp=(.1 if s in('BTCUSD','ETHUSD') else .05)/365;last={};nid=0
    for x in r.itertuples():
        t=np.datetime64(x.now);j=int(np.searchsorted(T,t,side='right'));sd=int(x.sd);R_=abs(x.e-x.sl)
        if j<6000 or j>len(C)-40 or R_<=0 or not at[j-1]>0: continue
        A=at[j-1];lo=(L if sd>0 else -H);a=max(j-60*max(x.f//5,1),0);z=np.flatnonzero(lo[a:j]<=sd*x.sl+1e-9*abs(x.sl)+.001*R_);tb=T[a+z[-1]]-m5 if len(z) else t
        key=(sd);m=None
        for q in reversed(last.get(key,[])):
            if t-q[2]>np.timedelta64(48,'h'): break
            if abs(x.sl-q[1])<=.03*A: m=q[0];break
        if m is None: nid+=1;m=nid
        last.setdefault(key,[]).append((m,x.sl,t));last[key]=last[key][-30:]
        e=int(np.searchsorted(T,t+np.timedelta64(21,'D'),side='right'));u=((H[j:e]-x.e) if sd>0 else(x.e-L[j:e]))/R_;v=((L[j:e]-x.e) if sd>0 else(x.e-H[j:e]))/R_;st=np.flatnonzero(v<=-1);st=st[0] if len(st) else I;nn=min(st,len(u));o=[];sw=swp*x.e/R_*1.4;dd=lambda k:(T[j+k]-t)/np.timedelta64(1,'D')
        for g in(1,2,3,5,10):
            w=np.flatnonzero(u>=g);w=w[0] if len(w) else I;kx=min(w,st,len(u)-1);o.append((g if w<st else min(-1,sd*(O[j+st]-x.e)/R_) if st<I else sd*(C[j+len(u)-1]-x.e)/R_)-sw*dd(kx))
        R.append((s,x.f,x.now,sd,x.e,x.sl,int(x.base),f'{s}{sd}{m}',tb,R_/A,A,co*x.e/R_,u[:nn].max() if nn else 0.,T[j+st] if st<I else np.datetime64('2030-01-01'),*o))
    q=pd.DataFrame(R,columns='s f now sd e sl base dno tb stop A cs pk out r1 r2 r3 r5 r10'.split())
    for m in HT:
        b=X.res(d,m) if m<1440 else d.resample('1D').agg(X.AG).dropna()
        for sd in(1,-1):
            z=q[q.sd==sd].sort_values('tb');f=htf(b,m,sd,[(y.tb,sd*y.sl,sd*y.e,y.A) for y in z.itertuples()])
            q.loc[z.index,[f'{a}{m}' for a in('tr','kind','age','fvg','fvg1','ob','ob1','liq','pos')]]=np.array(f,dtype=float)
    return q
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.imap_unordered(one,SS),ignore_index=True)
    q.sort_values('now').reset_index(drop=True).to_pickle('chain.pkl');print(len(q),q.dno.nunique(),q.base.value_counts().sort_index().to_dict())
    print(q[['tr60','tr240','tr1440','fvg60','fvg240','fvg1440','ob60','ob240','ob1440','liq60','liq240','liq1440']].agg(['mean']).round(2).to_string())
