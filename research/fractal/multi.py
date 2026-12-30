import pickle,numpy as np,pandas as pd,itertools
from lad import run,Q
TR=[x for _,x in pickle.load(open('lad_s15.pkl','rb'))];q=Q.loc[[x[0] for x in TR]];kn=((q.mv1440<-.2)&(q.wt60<-15)&(q.wt30<10)).values
com=np.where(q.s=='XAUUSD',.06,np.where(q.s.isin(['NAS100','US500','GER40']),0,5e-5))/q.R.values;M=~kn&(q.spr+com<=.2).values;TR=[x for x,a in zip(TR,M) if a];q=q[M];com=com[M];pk=np.array([x[4][min(x[5],len(x[4])-1)] for x in TR]);dy=q.day.values;days=np.array(sorted(set(dy)))
pf=lambda x:x[x>0].sum()/max(-x[x<0].sum(),1e-9)
def rep(n,y): y=y-com;g=pd.Series(y).groupby(dy).sum();a=[f"{y[(pk>=l)&(pk<h)].mean():+.1f}" for l,h in((-9,1),(1,2),(2,5),(5,10),(10,999))];print(f"{n:52s} {y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} t{y.sum()/np.sqrt((g**2).sum()):+.1f} | <1:{a[0]} 1–2:{a[1]} 2–5:{a[2]} 5–10:{a[3]} 10+:{a[4]} | забрали {np.maximum(y,0)[pk>=1].sum()/pk[pk>=1].sum():.0%} | половини {y[dy<'2026-12-15'].mean():+.2f} {y[dy>='2026-12-15'].mean():+.2f}")
CH=(15,30,45,60,120,180,300,600)
def chain(x,r0,cap,start=0,reset=True,kind='F'):   # cap(R) → скільки ТФ мають підтвердити
    ix,h,l,c,p,st,sg,_=x;ev=sorted((k,i) for i,m in enumerate(CH) for k in sg.get((kind,m),[]) if k<st);lv=start;p0=0
    for k,i in ev:
        P=p[k]
        if P<r0: continue
        if reset and lv>start and P>p0+1e-9: lv=start
        if i==lv or (i>lv and i<cap(P)):
            if lv==start: p0=P
            lv=i+1
        if lv>=cap(P): return c[k]
    return -1. if st<10**9 else c[-1]
def one(m,r0=1.): return np.array([run(x,[(r0,m)],'F') for x in TR])
if __name__=='__main__':
    print(len(TR));rep('був: з 1R S30, після 6R M5',np.array([run(x,[(1,30),(6,300)],'F') for x in TR]))
    # приклад
    ex=[(p,i) for i,p in enumerate(pk) if p>=10];
    for p,i in sorted(ex,reverse=True)[:12]:
        x=TR[i];y=run(x,[(1,30),(6,300)],'F');k=[a for a in x[6][('F',30)] if x[4][a]>=1];k0=k[0] if k else -1;r=q.iloc[i];print(r.now,r.s,'M',r.f,'L' if r.sd>0 else 'S',f"вхід {r.ent} пік {p:.1f}R закрили {y:.2f}R; S30 вперше при піку {x[4][k0]:.1f}R через {x[7][k0]/60:.0f} хв; пік через {x[7][int(np.argmax(x[1][:min(x[5],len(x[1]))]))]/60:.0f} хв; провал після виходу до {x[2][k0:int(np.argmax(x[1][:min(x[5],len(x[1]))]))+1].min():.1f}R")
    print('— частинами: кожен ТФ закриває свою частку');C={(m,r):one(m,r) for m in(15,30,45,60,120,300,600) for r in(.5,1)}
    for r in(.5,1):
        for S in((15,30,60,300),(30,60,300),(30,45,60,120,300),(15,30,45,60,120,300,600),(30,300),(30,300,600)): rep(f'частини {S} від {r}R',sum(C[m,r] for m in S)/len(S))
    print('— ланцюжок (кожен старший має підтвердити)')
    for r0 in(.5,1,1.5):
        for n,cap in {'S15→S30':lambda P:2,'S15→S45':lambda P:3,'S15→M1':lambda P:4,'S15→M2':lambda P:5,'росте: <3R до S30, <6R до M1, далі M5':lambda P:2 if P<3 else 4 if P<6 else 7,'росте: <2R S30, <5R S45, <10R M2, далі M5':lambda P:2 if P<2 else 3 if P<5 else 5 if P<10 else 7,'росте: <2R S45, <5R M1, далі M5':lambda P:3 if P<2 else 4 if P<5 else 7}.items():
            for rs in(True,False): rep(f'від {r0}R {n}{"" if rs else " без скидання"}',np.array([chain(x,r0,cap,reset=rs) for x in TR]))
