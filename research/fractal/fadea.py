import pandas as pd,numpy as np
q=pd.concat([pd.read_pickle(f) for f in __import__('glob').glob('fd_*.pkl')],ignore_index=True);q['w']=q.now.dt.to_period('W').astype(str);q['dd']=q.now.dt.date.astype(str);Y=q.now.dt.year
st=lambda y,w:f"{y.mean():+.3f}(t{y.sum()/np.sqrt((y.groupby(w).sum()**2).sum()):+.1f})"
for t,g in(('ГРУДЕНЬ, 9 ринків',q.p=='груд'),('9 ринків бота: 7 з хвилинками, до листопада',q.p.isin(['m1','нові'])),('інші 18 ринків, 2025 – лис 2026',q.p=='2026'),('2008–2015 M5',(q.p=='old')&(Y<2016)),('2016–2021 M5',(q.p=='old')&Y.between(2016,2021)),('2022–2026 M5',(q.p=='old')&(Y>=2022))):
    print('\n##',t)
    for n,m in(('беремо (блоку нема)',q.q==0),('блок 3–15×',(q.q>=3)&(q.q<15)),('блок 15–60×',(q.q>=15)&(q.q<60)),('блок ≥60×',q.q>=60)):
        a=q[g&m&(q.c<=.2)]
        if len(a)<50: continue
        k=a.dd if 'ГР' in t else a.w;print(f"{n:22s} n{len(a):6d} сетап до1R {(a.g1>0).mean():.1%} | У ЗВОРОТНИЙ БІК до1R {(a.r1>0).mean():.1%}, без витрат 1R {st(a.r1,k)} | чисто 1/2/3/5R",*(st(a[c]-a.c,k) for c in('r1','r2','r3','r5')))
