from ladder import *
import lad_run,conf
from month import lm
from multiprocessing import Pool
from valbt import P
def g1(s):
    d=lm(s);B={m:(d if m==1 else X.res(d,m)) for m in [1,3,5,15,30,60,120,240]};r=cand(B,[3,5,15,30,60,120]);T=(d.index+pd.Timedelta(minutes=1)).values.astype('datetime64[ns]');H,L,C=d.h.values,d.l.values,d.c.values;o=[]
    for x in r.itertuples():
        j=np.searchsorted(T,np.datetime64(x.now),side='right');n=min(j+x.f*200,len(C));R=abs(x.e-x.sl);u=((H[j:n]-x.e) if x.sd>0 else(x.e-L[j:n]))/R;v=((L[j:n]-x.e) if x.sd>0 else(x.e-H[j:n]))/R;z=np.flatnonzero(v<=-1);st=z[0] if len(z) else len(v)
        h=lambda k:(lambda a:k if len(a) and a[0]<st else(-1. if st<len(v) else (x.sd*(C[n-1]-x.e)/R if n>j else 0)))(np.flatnonzero(u>=k));o.append((h(1),h(3),dict(EURUSD=8e-5,GBPUSD=1e-4,XAUUSD=2.5e-4)[s]*x.e/R))
    r[['r1','r3','cs']]=o;r['s']=s;return r
if __name__=='__main__':
    with Pool(2) as p: a=pd.concat(p.map(g1,['EURUSD','GBPUSD','XAUUSD'],chunksize=1),ignore_index=True);b=pd.concat(p.map(conf.go,list(conf.COST)+list(conf.N),chunksize=1),ignore_index=True)
    a['std']=judge(a,[1,3,5,15,30,60,120,240],{1,3,5,15,30,60,120,240},None)[1];b['std']=judge(b,conf.M5,{5,15,30,60,120,240},None)[1];a.to_pickle('za.pkl');b.to_pickle('zb.pkl')
    L=pd.read_csv('labels.csv',parse_dates=['time'])
    print('--- твої відповіді')
    for x in L.itertuples():
        q=a[(a.s==x.sym)&(a.now==x.time)&(a.f==x.tf)&(a.sd==x.side)]
        if len(q): q=q.iloc[0];print(f'{x.sym[:3]} {x.time:%d.%m %H:%M} M{x.tf:<3} {x.answer:5s} блок {q["std"]:3d} | за FVG {q.mA:.2f} ATR ({q.mR:.0%}R) від дна {q.age} св. свіп {q.sw} попер.свіп {q.sp} тіло {q.body:.0%} тінь {q.wick:.0%} піво {q.npv} | R3 {q.r3:.0f} R1 {q.r1:.0f} | {x.why}')
    f=lambda y:f"n={len(y):6d} 1R {(y.r1>=.9).mean():.1%} PF3 {P(y.r3):.2f}→{P(y.r3-y.cs):.2f}"
    for t,r in(('23 ринки M15-H1',b),('  2008-2018',b[b.now<'2019']),('  2019-2026',b[b.now>='2019']),('EUR GBP XAU 2026 M3+',a[a.cs<.5])):
        v=r[r['std']==0];print('==',t,f(v))
        for n,q in(('свіп на свічці входу',v.sw==1),('без свіпу',v.sw==0),('свіп попередньої',v.sp==1),('жодного свіпу',(v.sw==0)&(v.sp==0)),('за FVG <0.1 ATR',v.mA<.1),('0.1-0.3',v.mA.between(.1,.3)),('0.3-0.6',v.mA.between(.3,.6)),('0.6-1',v.mA.between(.6,1)),('>1',v.mA>1),('від дна 1-3',v.age<=3),('4-6',v.age.between(4,6)),('7-12',v.age>6),('тіло>60%',v.body>.6),('тінь>40%',v.wick>.4),('чистий: без свіпу, >0.3, тіло>50%',(v.sw==0)&(v.sp==0)&(v.mA>.3)&(v.body>.5)),('чистий + від дна ≤4',(v.sw==0)&(v.sp==0)&(v.mA>.3)&(v.body>.5)&(v.age<=4)),('поганий: свіп і <0.3',((v.sw==1)|(v.sp==1))&(v.mA<.3))): print(f'   {n:34s}',f(v[q]))
