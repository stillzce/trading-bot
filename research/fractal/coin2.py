import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,coin
from coin import get,pos,rep,PF,Q,SS
from multiprocessing import Pool
def one(s):
    d,co=get(s);d=d[d.index>='2026-08-01'];T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L,C,O=(d[k].values for k in'hlco');o=[]
    for m in(5,10,15,30,60):
        b=X.res(d,m);E=b.index+pd.Timedelta(minutes=m);n=len(b);N=max(480//m,3)
        for sd in(1,-1):
            lo,hi=(b.l.values,b.h.values) if sd>0 else(-b.h.values,-b.l.values);c=sd*b.c.values;mn=pd.Series(lo).rolling(N).min().values;r4=pd.Series(lo).rolling(4).min().values;ev=np.flatnonzero((c[1:]>hi[:-1])&(r4[1:]<=mn[1:]))+1;last=None
            for i in ev[ev>N+4]:
                if E[i]<pd.Timestamp('2026-09-01'): continue
                k=i-3+int(np.argmin(lo[i-3:i+1]))
                if k==last: continue
                last=k;e=c[i];r=e-lo[k]
                if r<=0: continue
                j=int(np.searchsorted(T,np.datetime64(E[i]),side='right'));z=int(np.searchsorted(T,np.datetime64(E[i])+np.timedelta64(21,'D'),side='right'))
                if j>=len(C)-20: continue
                u=((H if sd>0 else -L)[j:z]-e)/r;v=((L if sd>0 else -H)[j:z]-e)/r;st=np.flatnonzero(v<=-1);nn=st[0] if len(st) else len(u);ls=min(-1,(sd*O[j+nn]-e)/r) if len(st) else (sd*C[min(z,len(C))-1]-e)/r;g=lambda t:(lambda w:float(t) if len(w) and w[0]<nn else ls)(np.flatnonzero(u>=t))
                o.append((s,m,E[i],sd,co*abs(e)/r,u[:nn].max() if nn else 0,T[j+nn] if len(st) else np.datetime64('2030-01-01'),g(1),g(3),r/abs(e)))
    return pd.DataFrame(o,columns='s f now sd cs pk out t1 t3 rp'.split())
if __name__=='__main__':
    with Pool(2) as p: c=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    Q['rp']=(Q.e-Q.sl).abs()/Q.e;a=pos(Q);print('подій від дна',len(c));rep('СЕТАПИ',a)
    # стільки ж подій на ринок+ТФ і з такими ж стопами: до кожного сетапу найближча за розміром стопа подія
    rg=np.random.default_rng(0);G={k:v for k,v in c.groupby(['s','f'])};GS={k:v for k,v in c.groupby('s')}
    for t in range(5):
        ix=[]
        for x in Q.itertuples():
            g=G.get((x.s,x.f),GS[x.s]);q=(np.log(g.rp/x.rp)).abs().values;w=np.argpartition(q,min(15,len(q)-1))[:15];ix.append(g.index[rg.choice(w)])
        rep(f'ДНО БЕЗ ПРАВИЛ {t+1}',pos(c.loc[ix].drop_duplicates()))
    ls=a.pk<1;print('дно сетапу пробито раніше ніж 1R:',round(ls.mean(),3));print('з усіх сетапів дно колись пробили за 21 день',round((a.out<pd.Timestamp('2029-01-01')).mean(),3))
