import pickle,numpy as np,pandas as pd
from first import D,s,TT
from msr3 import go,stats,extra
import msr3,msf
from msr import pf
A={'M15 за нас':lambda q:q.e900>0,'2+ ринки в плюсі':lambda q:q.ow>=2,'обидва':lambda q:(q.e900>0)&(q.ow>=2),'хоч одне':lambda q:(q.e900>0)|(q.ow>=2),'жодного':lambda q:(q.e900<=0)&(q.ow<2),'M15>10':lambda q:q.e900>10,'M15>20':lambda q:q.e900>20,'M15>-10':lambda q:q.e900>-10,'M5 за нас':lambda q:q.e300>0,'M15 і H1 за нас':lambda q:(q.e900>0)&(q.e3600>0),'M15 проти, H1 за нас':lambda q:(q.e900<=0)&(q.e3600>0)}
a=pd.concat([D['aut'],D['dec']]);rg=np.random.default_rng(0)
for n,f in A.items():
    m=f(a);print(f'{n:22s}',s(D['dec'][f(D['dec'])]),'|',s(D['aut'][f(D['aut'])]),'| міс',{k:round(v,2) for k,v in a[m].groupby('m').y.mean().items()},'решта',{k:round(v,2) for k,v in a[~m].groupby('m').y.mean().items()})
for n in('M15 за нас','2+ ринки в плюсі','хоч одне'):
    m=A[n](a).values;c=a.groupby(['day','s','sd']).ngroup().values;fr=pd.Series(m).groupby(c).mean().values;y=a.y.values;g=lambda w:(y*w).sum()/w.sum()-(y*(1-w)).sum()/(1-w).sum();o=g(fr[c]);print(n,'різниця',round(o,2),'p',np.mean([g(rg.permutation(fr)[c])>=o for _ in range(3000)]))
print('\nУСЯ СИСТЕМА: 0.25% + 0.05%, ризик ≤1.5%');K0,G0=msf.K,msf.G;live={}
def mkk(f):
    def k(r): return K0(r) and f(r)
    return k
# позначка 2+ ринки
key={}
for m in('dec','aut'):
    it=iter(D[m].ow.values)
    for r in TT[m]:
        if K0(r): r['ow']=next(it)
F={'як було':lambda r:True,'перші лише M15 за нас':lambda r:r['e900']>0,'перші: хоч одне':lambda r:r['e900']>0 or r['ow']>=2}
for ad,g in(('добори як були',G0),('добори теж M15 за нас',lambda r:G0(r) and r['e900']>0),('добори лише M15 проти',lambda r:G0(r) and r['e900']<=0)):
    for n,f in F.items():
        for wc in(.25,):
            msr3.K=mkk(f);msr3.G=g
            for m in('dec','aut'): L=go(TT[m],wc,.05,1.5,99);stats(L,f'{m} {n}; {ad}');extra(L)
