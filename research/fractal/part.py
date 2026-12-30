import sys,pickle,numpy as np,pandas as pd
from lad import run,Q
sys.argv=[sys.argv[0],sys.argv[1]]
from lada import TR,q,dy,days,pk,cheap,pf,t
kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;base=15 if sys.argv[1]=='s15' else 1
def TP(T): return np.array([T if x[4][min(x[5],len(x[4])-1)]>=T and np.searchsorted(x[4],T)<=min(x[5],len(x[4])-1) and np.searchsorted(x[4],T)!=x[5] else(-1. if x[5]<10**9 else x[3][-1]) for x in TR])
def TPbe(T,a,s):  # ціль T, після a стоп на s
    o=[]
    for x in TR:
        ix,h,l,c,p,st=x[:6];i=np.searchsorted(p,T);j=np.searchsorted(p,a);n=len(c)
        if j<n and j<st:
            b=np.flatnonzero(l[j+1:]<=s);b=j+1+b[0] if len(b) else 10**9;o.append(T if i<n and i<b else s if b<10**9 else c[-1])
        else: o.append(-1. if st<10**9 else c[-1])
    return np.array(o)
g=lambda r0:np.array([run(x,[(r0,30),(3*r0 if r0>=1 else 2,60),(6,300)],'F') for x in TR])
A={m:TP(m) for m in(.3,.5,1,2,3,5,10)};G=g(1)
def rep(n,y): print(f"{n:58s} {y.mean():+.3f}R PF{pf(y):.2f} WR{(y>0).mean():.0%} t{t(y):+.1f} | без ножа {y[~kn].mean():+.3f} PF{pf(y[~kn]):.2f} | половини {y[dy<'2026-12-15'].mean():+.2f} {y[dy>='2026-12-15'].mean():+.2f}")
if __name__=='__main__':
    rep('сходинка від 1R (30с→М1→М5)',G)
    for n,w in {'¼ на 0.3R, ¼ 1R, ¼ 3R, ¼ сходинка':[(.25,A[.3]),(.25,A[1]),(.25,A[3]),(.25,G)],'⅓ на 0.5R, ⅓ 2R, ⅓ сходинка':[(1/3,A[.5]),(1/3,A[2]),(1/3,G)],'½ на 1R, ½ сходинка':[(.5,A[1]),(.5,G)],'½ на 1R, ¼ 3R, ¼ 10R':[(.5,A[1]),(.25,A[3]),(.25,A[10])],'⅓ 1R, ⅓ 5R, ⅓ сходинка':[(1/3,A[1]),(1/3,A[5]),(1/3,G)]}.items(): rep(n,sum(a*b for a,b in w))
    for T in(2,3,5,10):
        for a,s in((1,0.),(1,.5),(.5,0.)): rep(f'ціль {T}R, після {a}R стоп на {s}',TPbe(T,a,s))
