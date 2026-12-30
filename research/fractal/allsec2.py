import pickle,numpy as np,pandas as pd
from allsec import TF
from lad import run,Q
TR=pickle.load(open('allsec.pkl','rb'));q=Q.loc[[x[0] for x in TR]];kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values;com=np.where(q.s=='XAUUSD',.06,np.where(q.s.isin(['NAS100','US500','GER40']),0,5e-5))/q.R.values;M=~kn&(q.spr+com<=.2).values;TR=[x for x,a in zip(TR,M) if a];q=q[M];com=com[M];pk=np.array([x[4][min(x[5],len(x[4])-1)] for x in TR]);pf=lambda x:x[x>0].sum()/max(-x[x<0].sum(),1e-9);print('угод',len(TR))
def rep(n,y): y=y-com;print(f"{n:46s} {y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} | "+' '.join(f"{a}:{y[(pk>=l)&(pk<h)].mean():+.1f}" for a,l,h in(('<1',-9,1),('1–2',1,2),('2–5',2,5),('5–10',5,10),('10+',10,999))))
Y={m:np.array([run(x,[(1,m)],'F') for x in TR])-com for m in TF}
print('кожен ТФ, вести від 1R:');print(' '.join(f"S{m}:{Y[m].mean():+.2f}" for m in TF))
def dens(x,r0,th,lo=20,hi=60,win=None):   # частка ТФ lo..hi, що дали розворот після останнього максимуму
    ix,h,l,c,p,st,sg,tt=x;T=[m for m in TF if lo<=m<=hi];ev=sorted((k,m) for m in T for k in sg[('F',m)] if k<st and p[k]>=r0);S=set();P=0
    for k,m in ev:
        if p[k]>P+1e-9: S=set();P=p[k]
        S.add(m)
        t=th(p[k]) if callable(th) else th
        if len(S)>=t*len(T): return c[k]
    return -1. if st<10**9 else c[-1]
if __name__=='__main__':
    rep('S30 з 1R',np.array([run(x,[(1,30)],'F') for x in TR]));rep('S30 з 1R, M5 після 6R',np.array([run(x,[(1,30),(6,300)],'F') for x in TR]))
    for r0 in(.5,1):
        for lo,hi in((20,60),(20,120),(5,60)):
            for th in(.05,.1,.2,.3,.5,.7): rep(f'від {r0}R, розворот на ≥{th:.0%} ТФ S{lo}–S{hi}',np.array([dens(x,r0,th,lo,hi) for x in TR]))
    for n,f in {'росте: 10% → 30% (3R) → 50% (6R)':lambda P:.1 if P<3 else .3 if P<6 else .5,'росте: 20% → 50% (3R) → 70% (6R)':lambda P:.2 if P<3 else .5 if P<6 else .7}.items(): rep(n+' S20–S120',np.array([dens(x,1,f,20,120) for x in TR]))
