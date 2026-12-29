import numpy as np,pandas as pd
q=pd.read_pickle('htf.pkl');q['tr']=q.now<'2020-01-01';q['wk']=q.s+q.now.dt.to_period('W').astype(str);TF=(15,30,60,240)
MN=('до закриття тілом','до повного фулфілу','до половини','до дотику')
for md in range(4):
    N=np.full((len(q),4),1e9);XX=np.full((len(q),4),1e9)
    for i,m in enumerate(TF): ok=(q.f<m).values;N[ok,i]=q[f'n{m}_{md}'].values[ok];XX[ok,i]=q[f'x{m}_{md}'].values[ok]
    q[f'd{md}']=N.min(1);k=N.argmin(1);q[f'e{md}']=XX[np.arange(len(q)),k];q[f'k{md}']=k
def T(a,b,c):
    A,B=a[c]-a[c].mean(),b[c]-b[c].mean();sa=(A.groupby(a.wk).sum()**2).sum()/len(a)**2;sb=(B.groupby(b.wk).sum()**2).sum()/len(b)**2;return a[c].mean()-b[c].mean(),(a[c].mean()-b[c].mean())/np.sqrt(sa+sb)
q['w1']=(q.peak>=1)*1.;q['n5']=q.r5-q.cs;q['n3']=q.r3-q.cs
print('1) Де стоїть найближча старша FVG, і скільки доходить')
for md in range(4):
    print('--',MN[md])
    for n,a,b in(('вхід уже в ній',-1,1e-9),('до 1R',1e-9,1),('1–2R',1,2),('2–5R',2,5),('шлях чистий >5R',5,1e18)):
        s=f'{n:18s}'
        for tr in(True,False): x=q[(q.tr==tr)&(q[f'd{md}']>a)&(q[f'd{md}']<=b)];s+=f" | {'08–19' if tr else '20–26'} n{len(x):6d} ≥1R {x.w1.mean():.1%} ≥3R {(x.peak>=3).mean():.1%} ≥5R {(x.peak>=5).mean():.1%} 1R {(x.r1-x.cs).mean():+.3f} 5R {x.n5.mean():+.3f} без спр {x.r5.mean():+.3f}"
        print(s)
    for tr in(True,False):
        z=q[q.tr==tr];A,B=z[z[f'd{md}']>2],z[z[f'd{md}']<=1];print('   чисто >2R мінус зона ≤1R:','пошук' if tr else 'ПЕРЕВ','≥1R %+.3f t%.1f'%T(A,B,'w1'),'5R %+.3f t%.1f'%T(A,B,'n5'))
print('\n2) Серед тих, що НЕ дійшли до 1R, і тих, що дійшли: частка зі старшою FVG ближче 1R');
for md in(0,1): print(MN[md],f"не дійшли {(q[q.w1==0][f'd{md}']<=1).mean():.1%}, дійшли {(q[q.w1==1][f'd{md}']<=1).mean():.1%}")
print('\n3) Ціна дійшла до зони (0.3–3R попереду). Чи йде далі ще +1R? Порівняння з тим самим місцем без зони')
rng=np.random.default_rng(0)
for md in(0,1):
    d=q[f'd{md}'].values;e=q[f'e{md}'].values;z=(d>.3)&(d<=3);free=q[d>8];gd=rng.choice(d[z],len(free)*3);gp=np.tile(free.peak.values,3);gt=np.tile(free.tr.values,3);ge=rng.choice(np.flatnonzero(z),len(gd));wd=(e-d)[ge]
    for tr in(True,False):
        m=z&(q.tr.values==tr)&(q.peak.values>=d);g=(gt==tr)&(gp>=gd);pk=q.peak.values
        o=[]
        for a,b in((.3,1),(1,2),(2,3)):
            mm=m&(d>a)&(d<=b);gg=g&(gd>a)&(gd<=b);th=((gd[gg]+1)/(gd[gg]+2)).mean();o.append(f'{a}–{b}R: із зоною {(pk[mm]>=d[mm]+1).mean():.1%} (n{mm.sum()}), без {(gp[gg]>=gd[gg]+1).mean():.1%}, монетка {th:.1%}; розворот усередині зони {(pk[mm]<e[mm]).mean():.1%} проти {(gp[gg]<gd[gg]+wd[gg]).mean():.1%}')
        print(MN[md],'08–19' if tr else '20–26',*o,sep='\n    ')
print('\n4) окремо по ТФ зони, ближче 1R (до закриття тілом) проти відсутності зони цього ТФ до 5R')
for m in TF:
    for tr in(True,False): z=q[(q.tr==tr)&(q.f<m)];A,B=z[z[f'n{m}_0']<=1],z[z[f'n{m}_0']>5];print(m,'пошук' if tr else 'ПЕРЕВ',f'зона {A.w1.mean():.1%} (n{len(A)}) чисто {B.w1.mean():.1%} (n{len(B)})','різниця %+.3f t%.1f'%T(B,A,'w1'),'5R %+.3f t%.1f'%T(B,A,'n5'))
print('\n5) лише сетапи M5');z=q[q.f==5]
for tr in(True,False): x=z[z.tr==tr];print('пошук' if tr else 'ПЕРЕВ',[(n,len(y),f'{y.w1.mean():.1%}',f'{y.n5.mean():+.3f}') for n,y in(('M15/M30 до 1R',x[(x[['n15_0','n30_0']].min(axis=1)<=1)]),('чисто >3R',x[x.d0>3]))])
print('\n6) спред по групах',q.groupby(pd.cut(q.d0,[-1,1e-9,1,2,5,1e18])).cs.median().round(3).to_dict())
c=q[q.cs<=.1]
for tr in(True,False): x=c[c.tr==tr];print('дешевий спред','пошук' if tr else 'ПЕРЕВ',[(n,len(y),f'{y.w1.mean():.1%}',f'{y.n5.mean():+.3f}') for n,y in(('зона ≤1R',x[x.d0<=1]),('чисто >5R',x[x.d0>5]))])
