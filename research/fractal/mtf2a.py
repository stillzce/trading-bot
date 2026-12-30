import pandas as pd,numpy as np,os,itertools
for w in('new','old'):
    if not os.path.exists(f'mtf2_{w}.pkl'): continue
    q=pd.read_pickle(f'mtf2_{w}.pkl');q['now']=pd.to_datetime(q.now);q['wk']=q.now.dt.to_period('W').astype(str);Y=q.now.dt.year;R=q.b/q.B
    st=lambda y,a:f"{y.mean():+.3f}(t{y.sum()/np.sqrt((y.groupby(a.wk).sum()**2).sum()):+.1f})"
    print('\n####',w,len(q))
    for cap in(.1,.05):
        print('спред ≤',cap,'| чисто: 1R 3R 5R 10R')
        for n,m in(('звичайний сетап, старшої ідеї нема',q.cls==0),('старша ідея жива, не повернення',q.cls==1),('ПОВЕРНЕННЯ в живу ідею',q.cls==2),('  дно ≤1/8 ТФ ідеї',(q.cls==2)&(R<=1/8)),('  дно 1/8–1 ТФ ідеї',(q.cls==2)&(R>1/8)),('  після старшої зони',(q.cls==2)&(q.zt>=q.B)),('  відкат ≥0.5R',(q.cls==2)&(q.dep>=.5)),('  відкат >0, <0.5R',(q.cls==2)&(q.dep<.5)&(q.dep>0)),('  повернення вище виходу',(q.cls==2)&(q.dep<=0)),('випадковий вхід',q.cls==9)):
            a=q[m&(q.cs<=cap)]
            if len(a)<50: continue
            x=f"{n:36s} n{len(a):6d} "+' '.join(st(a[g]-a.cs,a) for g in('g1','g3','g5','g10'))+f" | без спреду 5R {a.g5.mean():+.3f}"
            if w=='old': x+=' | 5R чисто '+' '.join(f"{(z.g5-z.cs).mean():+.2f}" for _,z in a.groupby(pd.cut(Y[a.index],[0,2015,2019,2022,2027])))
            print(x)
    a=q[(q.cls==2)&(q.cs<=.1)];z=(a.g5-a.cs).groupby(a.s).agg(['mean','size']);print('ринків у плюсі',(z['mean']>0).sum(),'із',len(z),'| лонг/шорт',(a.g5-a.cs).groupby(a.sd).mean().round(3).to_dict())
