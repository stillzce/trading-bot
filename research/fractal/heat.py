"""24.12: (а) M1 уже в протилежній зоні в момент входу -> розворот проти; (б) старші ТФ самі біля зони (перегріті) -> рано."""
import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X
from exl import get,COST,N
from month import lm
from valbt import P
from multiprocessing import Pool
def feat(d,ST,MS,EN,co,s):
    B={m:(d if m==ST else X.res(d,m)) for m in MS};r=X.signals(B,EN);r=r[(r.blk==0)&~r.sweep.astype(bool)].sort_values('now');r=r[~(r.sd.astype(str)+r.sl.round(7).astype(str)+r.f.astype(str)).duplicated()].copy()
    E={m:(B[m].index+pd.Timedelta(minutes=m)).values.astype('datetime64[ns]') for m in MS};W={m:X.wt(B[m]) for m in MS};n=r.now.values.astype('datetime64[ns]');V={m:W[m][np.maximum(np.searchsorted(E[m],n,side='right')-1,0)]*r.sd.values for m in MS}
    f=r.f.values;A=np.stack([V[m] for m in MS]);M=np.array(MS)[:,None];hi=np.where((M>=3*f)&(M<=12*f),A,np.nan);r['hi']=np.nanmean(hi,0);r['himin']=np.nanmin(hi,0);r['lo']=np.where(f>=3*ST,V[ST],np.nan)
    T=(d.index+pd.Timedelta(minutes=ST)).values.astype('datetime64[ns]');H,L,C,O=d.h.values,d.l.values,d.c.values,d.o.values;o=[]
    for x in r.itertuples():
        j=np.searchsorted(T,np.datetime64(x.now),side='right');k=min(j+max(x.f*200//ST,60),len(C));R=abs(x.e-x.sl);u=((H[j:k]-x.e) if x.sd>0 else(x.e-L[j:k]))/R;v=((L[j:k]-x.e) if x.sd>0 else(x.e-H[j:k]))/R
        if not len(u): o.append((np.nan,)*3);continue
        z=np.flatnonzero(v<=-1);st=z[0] if len(z) else 10**9
        h=lambda q:(lambda a:float(q) if len(a) and a[0]<st else(-1. if st<10**9 else x.sd*(C[k-1]-x.e)/R))(np.flatnonzero(u>=q));o.append((h(1),h(3),h(5)))
    r[['r1','r3','r5']]=o;r['cs']=co*r.e/(r.e-r.sl).abs();r['s']=s;return r.dropna(subset=['r1'])[['s','f','now','sd','e','sl','hi','himin','lo','near','r1','r3','r5','cs']]
def g5(s): d,co=get(s);return feat(d,5,[*range(5,31,5),45,60,90,120,180,240,360,720],[5,10,15,20,30,45,60],co,s)
def g1(s): return feat(lm(s),1,[1,2,3,5,7,10,15,20,30,45,60,90,120,180,240,360],[3,4,5,6,7,8,9,10,15,20,30],dict(EURUSD=8e-5,GBPUSD=1e-4,XAUUSD=2.5e-4)[s],s)
if __name__=='__main__':
    with Pool(2) as p: b=pd.concat(p.map(g5,list(COST)+list(N),chunksize=1),ignore_index=True);a=pd.concat(p.map(g1,['EURUSD','GBPUSD','XAUUSD'],chunksize=1),ignore_index=True)
    a.to_pickle('heat1.pkl');b.to_pickle('heat5.pkl');a=a[a.cs<.5];b=b[b.cs<.5]
    def row(t,q):
        if len(q)<40: print(f'   {t:32s} n={len(q)}');return
        w=(q.r1>=1).mean();print(f'   {t:32s} n={len(q):6d} 1R {w:.1%} ±{(w*(1-w)/len(q))**.5*2:.1%} | брутто PF3 {P(q.r3):.2f} PF5 {P(q.r5):.2f} | нетто PF1 {P(q.r1-q.cs):.2f} PF3 {P(q.r3-q.cs):.2f}')
    for t,r in(('23 ринки до 2019',b[b.now<'2019']),('23 ринки 2019+',b[b.now>='2019']),('2026 M1: EUR GBP XAU',a)):
        print('==',t);row('усі',r);print('  старші ТФ, середній WT у бік угоди (−60 = перегріті)')
        for x,y in((-99,-50),(-50,-35),(-35,-20),(-20,0),(0,20),(20,99)): row(f'{x}..{y}',r[(r.hi>x)&(r.hi<=y)])
        print('  хоч один старший ≤ −50');row('так',r[r.himin<=-50]);row('ні',r[r.himin>-50])
        print('  найменший ТФ у момент входу (+60 = уже перегрітий проти нас)')
        for x,y in((-99,-20),(-20,0),(0,20),(20,45),(45,60),(60,99)): row(f'{x}..{y}',r[(r.lo>x)&(r.lo<=y)])
        row('обидва добрі: hi>-20, lo<45',r[(r.hi>-20)&~(r.lo>=45)]);row('обидва погані: hi<-35 або lo>=45',r[(r.hi<-35)|(r.lo>=45)])
