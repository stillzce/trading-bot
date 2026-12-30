# стійкість S30: той самий ТФ, але свічки починаються зі зсувом; усі 327 угод грудня, дані S15
import pickle,numpy as np,pandas as pd,lad as LD
from multiprocessing import Pool
Q=LD.Q;CF=[(30,0),(30,15),(45,0),(45,15),(45,30),(60,0),(60,15),(60,30),(60,45),(75,0),(90,0),(90,45),(105,0),(120,0),(120,60),(15,0),(300,0),(300,150)]
def one(s):
    D0,_=LD.load(s,'s15');res={}
    base=None
    for m,ph in CF:
        LD.SEC=[m];D=D0.copy();D.index=D0.index.values+ph   # зсув фази
        S=LD.opp(D,15);S={(m,sd):(v[0]-ph,v[1]-ph) for (m,sd),v in S.items()};res[m,ph]=S
    A={}
    for k,S in res.items():
        for (m,sd),v in S.items(): A[k,sd]=v
    LD.opp=lambda D,b:A;LD.SEC=[];_l=LD.load;LD.load=lambda *a:(D0,15);r=LD.one((s,'s15'))[1];LD.load=_l;return r
if __name__=='__main__':
    import importlib
    with Pool(2,maxtasksperchild=1) as p: r=p.map(one,Q.s.unique(),chunksize=1)
    TR=[x for o in r for x in o];q=Q.loc[[x[0] for x in TR]];kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;com=np.where(q.s=='XAUUSD',.06,np.where(q.s.isin(['NAS100','US500','GER40']),0,5e-5))/q.R.values
    pf=lambda x:x[x>0].sum()/-x[x<0].sum();fs=pd.to_datetime(q.now).values<np.datetime64('2026-12-16')
    for nm,M in(('без ножа, витрати ≤0.2R',~kn&(q.spr+com<=.2).values),('без ножа, усі',~kn)):
        T=[x for x,a in zip(TR,M) if a];cc=com[M];f=fs[M];print(nm,len(T))
        for c in CF:
            for pl,n in(([(1,c)],'з 1R'),([(1,c),(6,(300,0))],'M5 з 6R')):
                y=np.array([LD.run(x,pl,'F') for x in T])-cc;print(f'  S{c[0]} зсув {c[1]:3d} {n:8s} {y.mean():+.3f} PF {pf(y):.2f} | половини {y[f].mean():+.2f} {y[~f].mean():+.2f}')
