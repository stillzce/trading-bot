import pickle,numpy as np,pandas as pd,itertools
from lad import run,Q
TR=[x for _,x in pickle.load(open('lad2_s15.pkl','rb'))];q=Q.loc[[x[0] for x in TR]];kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values
com=np.where(q.s=='XAUUSD',.06,np.where(q.s.isin(['NAS100','US500','GER40']),0,5e-5))/q.R.values;M=~kn&(q.spr+com<=.2).values;TR=[x for x,a in zip(TR,M) if a];q=q[M];com=com[M];pk=np.array([x[4][min(x[5],len(x[4])-1)] for x in TR]);dy=q.day.values;days=np.array(sorted(set(dy)))
pf=lambda x:x[x>0].sum()/max(-x[x<0].sum(),1e-9)
def rep(n,y): y=y-com;g=pd.Series(y).groupby(dy).sum();a=[f"{y[(pk>=l)&(pk<h)].mean():+.1f}" for l,h in((-9,1),(1,2),(2,5),(5,10),(10,999))];print(f"{n:52s} {y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} t{y.sum()/np.sqrt((g**2).sum()):+.1f} | <1:{a[0]} 1–2:{a[1]} 2–5:{a[2]} 5–10:{a[3]} 10+:{a[4]} | забрали {np.maximum(y,0)[pk>=1].sum()/pk[pk>=1].sum():.0%} | половини {y[dy<'2026-12-15'].mean():+.2f} {y[dy>='2026-12-15'].mean():+.2f}")
CH=(15,30,45,60,120,180,300,600)

spr=q.spr.values
def chain(x,r0,cap,win=None,reset=True):   # строго по черзі: S15 → S30 → S45 …; новий максимум скидає
    ix,h,l,c,p,st,sg,tt=x;ev=sorted((k,i) for i,m in enumerate(CH) for k in sg[('F',m)] if k<st);lv=0;p0=0
    for k,i in ev:
        P=p[k]
        if P<r0: continue
        if reset and lv and P>p0+1e-9: lv=0
        if i==lv:
            if lv==0: p0=P
            lv+=1
        elif lv and i>lv and i<cap(P): lv=i+1        # старший уже підтвердив сам, коли ланцюжок іде
        if lv>=cap(P): return c[k],k
    return (-1.,st) if st<10**9 else (c[-1],len(c)-1)
def single(x,plan):
    ix,h,l,c,p,st,sg,tt=x;b=len(c)-1
    for i,(r0,m) in enumerate(plan):
        r1=plan[i+1][0] if i+1<len(plan) else 1e9;k=sg[('F',m)];k=k[(p[k]>=r0)&(p[k]<r1)]
        if len(k): b=min(b,k[0])
    return (-1.,st) if st<=b else (c[b],b)
def reent(x,first,mi,mo,cost,n=20,maxh=72,stopmode='low'):   # після виходу: сигнал у наш бік на mi → назад, вихід на mo проти нас; старий стоп має бути цілий
    y,k=first;tot=y;legs=0;ix,h,l,c,p,st,sg,tt=x
    if k>=st or k>=len(c)-1 or y<=-1: return tot,0
    while legs<n:
        a=sg[('f',mi)];a=a[(a>k)&(a<st)];
        if not len(a): break
        e=a[0];s=l[k:e+1].min() if stopmode=='low' else -1.;E=c[e]+cost[0]
        if E-s<.05: k=e;continue
        o=sg[('F',mo)];o=o[o>e];r=E-s;pp=np.maximum.accumulate(h[e+1:]) if e+1<len(h) else np.array([0.]);o=o[pp[o-e-1]>=E+r] if len(o) else o   # від 1 свого ризику
        z=np.flatnonzero(l[e+1:]<=s);z=e+1+z[0] if len(z) else 10**9;x_=o[0] if len(o) else len(c)-1
        if z<=x_: tot+=s-E-cost[1];k=z
        else: tot+=c[x_]-E-cost[1];k=x_
        legs+=1
        if k>=st or k>=len(c)-1: break
    return tot,legs
if __name__=='__main__':
    base=[single(x,[(1,30),(6,300)]) for x in TR];rep('S30 з 1R, M5 після 6R',np.array([b[0] for b in base]))
    for r0 in(.5,1,1.5):
        for n,cap in {'S15→S30':lambda P:2,'S15→S30→S45':lambda P:3,'S15→…→M1':lambda P:4,'S15→…→M2':lambda P:5,'росте <3R S30, <6R M1, далі M5':lambda P:2 if P<3 else 4 if P<6 else 7,'росте <2R S30, <5R S45, <10R M2, далі M5':lambda P:2 if P<2 else 3 if P<5 else 5 if P<10 else 7}.items(): rep(f'ланцюжок від {r0}R {n}',np.array([chain(x,r0,cap)[0] for x in TR]))
    print('— вихід + повернення');C=[(a,b) for a,b in zip(spr,com)]
    for mi in(15,30,45,60,120):
        for mo in(30,45,60,120,300):
            if mo<mi: continue
            for sm in('low','old'):
                z=[reent(x,b,mi,mo,c,stopmode=sm) for x,b,c in zip(TR,base,C)];rep(f'повернення {mi}с, вихід {mo}с, стоп {sm} (ще {sum(a[1] for a in z)} входів)',np.array([a[0] for a in z]))
