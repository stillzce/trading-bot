from ladder import *
from valbt import P
from month import lm
r=pd.read_pickle('lad.pkl');L=pd.read_csv('labels.csv',parse_dates=['time']);L=L[(L.answer!='maybe')&(L.time<'2026-12-22')]
STD={1,3,5,15,30,60,120,240};TV=STD|{45,180};EX=STD|{2,4,6,7,10,20,45,180,360};A=set(ALL)|{240}
V={'звичні ТФ (зараз)':(STD,None),'+ вибрані екзотичні':(EX,None),'кожна хвилина, будь-який старший':(A,None)}
for g in(0,1,2,3,5): V[f'драбина кожна хв, розрив ≤{g}']=(A,g)
V['драбина звичні, розрив 0']=(STD,0);V['драбина екзот, розрив 1']=(EX,1)
AL=sorted(A)
# вихідні результати до стопа (M1)
import os
if not os.path.exists('lad2.pkl'):
    out=[]
    for s,q in r[r.f>=3].groupby('s'):
        d=lm(s);T=(d.index+pd.Timedelta(minutes=1)).values.astype('datetime64[ns]');H,Lo,C=d.h.values,d.l.values,d.c.values;X_=[]
        for x in q.itertuples():
            j=np.searchsorted(T,np.datetime64(x.now),side='right');n=min(j+x.f*200,len(C));R=abs(x.e-x.sl);u=((H[j:n]-x.e) if x.sd>0 else(x.e-Lo[j:n]))/R;v=((Lo[j:n]-x.e) if x.sd>0 else(x.e-H[j:n]))/R
            z=np.flatnonzero(v<=-1);st=z[0] if len(z) else len(v)
            def h(k): a=np.flatnonzero(u>=k);return k if len(a) and a[0]<st else (-1. if st<len(v) else (x.sd*(C[n-1]-x.e)/R if n>j else 0))
            X_.append((h(1),h(2),h(3),h(5),dict(EURUSD=8e-5,GBPUSD=1e-4,XAUUSD=2.5e-4)[s]*x.e/R))
        q=q.copy();q[['r1','r2','r3','r5','cs']]=X_;out.append(q)
    pd.concat(out).to_pickle('lad2.pkl')
o=pd.read_pickle('lad2.pkl').reset_index(drop=True);o=o[o.cs<.5].reset_index(drop=True);res={}
for k,(use,g) in V.items():
    ok=0;bad=[]
    for i,x in L.reset_index(drop=True).iterrows():
        q=r[(r.s==x.sym)&(r.now==x.time)&(r.f==x.tf)&(r.sd==x.side)]
        if len(q): b,bl=judge(q,AL,use,g);a='yes' if bl[0]==0 else 'no'
        else: b=[0];bl=[-9];a='no'
        ok+=a==x.answer
        if a!=x.answer: bad.append(f"{x.sym[:3]} {x.time:%d.%m %H:%M} він {x.answer} (база M{b[0]}, блок {bl[0]})")
    b,bl=judge(o,AL,use,g);y=o[(bl==0)&o.f.isin([3,5,15,30,60,120,240])];z=y[y.f>=15];res[k]=set(y.index)
    f=lambda y:f"n={len(y)} 1R {(y.r1>=1).mean():.1%} PF1 {P(y.r1):.2f} PF3 {P(y.r3):.2f}→{P(y.r3-y.cs):.2f} PF5 {P(y.r5):.2f}"
    print(f'{k:36s} збіг {ok}/{len(L)} | M3+ {f(y)} | M15+ {f(z)}');print('      ',bad)
