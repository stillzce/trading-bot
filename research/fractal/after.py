# чи видно валідність ПІСЛЯ входу: стан угоди через k свічок M5 проти чесного очікування (мартингал: очікуваний підсумок = поточний R)
import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('htf.pkl')[['s','f','now','sd','e','sl','peak','cs']]
KS=(1,3,6,12,24,48,96)
def one(s):
    q=Q[Q.s==s].reset_index(drop=True);d,_=get(s);d=d[~d.index.duplicated()].sort_index();te=(d.index+pd.Timedelta(minutes=5)).values;H,L,C=(d[x].values for x in'hlc');out=[]
    J=np.searchsorted(te,q.now.values,side='right');N=len(C)
    for i,(j,sd,e,sl,f) in enumerate(zip(J,q.sd.values,q.e.values,q.sl.values,q.f.values)):
        n=min(j+2880,N)
        if n-j<100: continue
        R=abs(e-sl);u=((H[j:n] if sd>0 else -L[j:n])-sd*e)/R;v=((L[j:n] if sd>0 else -H[j:n])-sd*e)/R;c=(sd*C[j:n]-sd*e)/R
        a=np.flatnonzero(v<=-1);st=a[0] if len(a) else 10**9;res=[]
        for t in(1,3,5):
            a=np.flatnonzero(u>=t);z=a[0] if len(a) else 10**9;res+=[z,t if z<st else(-1. if st<10**9 else c[-1])]
        for k in KS:
            if min(st,res[0])<k: break
            out.append((i,k,c[k-1],u[:k].max(),v[:k].min(),(c[:k]>0).mean(),c[k-1]-(c[k-2] if k>1 else 0),res[1],res[3],res[5]))
    o=pd.DataFrame(out,columns='i k x mfe mae fr last o1 o3 o5'.split());return o.join(q,on='i')
if __name__=='__main__':
    with Pool(2) as p: o=pd.concat(p.map(one,sorted(Q.s.unique()),chunksize=1),ignore_index=True)
    o.to_pickle('after.pkl');Y=o.now.dt.year;P=[Y<=2015,Y.between(2016,2019),Y.between(2020,2022),Y>=2023];o['wk']=o.now.dt.to_period('W').astype(str)
    for t in(1,3,5): o[f'g{t}']=o[f'o{t}']-o.x
    def tt(a,c): z=a[c].groupby(a.wk).sum();return a[c].sum()/np.sqrt((z**2).sum())
    print('дод. R від утримання проти виходу зараз (0 = рухається випадково)')
    B={'мертва: ≤ -0.5R':o.x<=-.5,'-0.5..-0.2':(o.x>-.5)&(o.x<=-.2),'біля входу':o.x.abs()<.2,'+0.2..+0.5':(o.x>=.2)&(o.x<.5),'≥ +0.5R':o.x>=.5,'жодного разу не була в плюсі >0.1R':o.mfe<.1,'майже без просадки (mae>-0.1)':o.mae>-.1,'була +0.5 і повернулась до 0':(o.mfe>=.5)&(o.x<=.05),'була -0.5 і повернулась вище 0':(o.mae<=-.5)&(o.x>=0),'весь час у плюсі':o.fr==1,'весь час у мінусі':o.fr==0}
    for k in KS:
        K=o.k==k;print(f'\n== через {k*5} хв, живих {K.sum()}')
        for n,m in B.items():
            a=o[K&m]
            if len(a)<500: continue
            print(f"{n:38s} n{len(a):6d} зараз {a.x.mean():+.2f} | до1R {a.g1.mean():+.3f} t{tt(a,'g1'):+.1f} | до3R {a.g3.mean():+.3f} "+' '.join(f"{a.g3[p[a.index]].mean():+.2f}" for p in P)+f" t{tt(a,'g3'):+.1f} | до5R {a.g5.mean():+.3f} t{tt(a,'g5'):+.1f}")
