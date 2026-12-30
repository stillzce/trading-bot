import pandas as pd,numpy as np,os,sys
def st(y,w): return f"{y.mean():+.3f} t{y.sum()/np.sqrt((y.groupby(w).sum()**2).sum()):+.1f}"
for w,t in(('sec','СЕКУНДИ, грудень 2026, 9 ринків'),('new','ХВИЛИНИ, 2026, 22 ринки'),('old','2008–2026, 23 ринки, від M5')):
    if not os.path.exists(f'mtf_ev_{w}.pkl'): continue
    e=pd.read_pickle(f'mtf_ev_{w}.pkl');r=pd.read_pickle(f'mtf_rt_{w}.pkl');e['wk']=pd.to_datetime(e.now).dt.to_period('W' if w!='sec' else 'D').astype(str);r['wk']=pd.to_datetime(r.now).dt.to_period('W' if w!='sec' else 'D').astype(str);e=e.rename(columns={'at':'pos'});e['net']=e.save-e.cs
    print(f'\n######## {t}: виходів {len(e)}, повернень {len(r)}');Y=pd.to_datetime(e.now).dt.year
    print('ВИЙТИ НА ЗУСТРІЧНІЙ ВЕРШИНІ Й ПОВЕРНУТИСЬ, виграш проти «тримати», R старшої ідеї (до спреду) | після спреду')
    q=e[e.pos>.3]
    for n,m in(('усі в плюсі >0.3R',q.pos>0),('без свіжої зони',q.zt==0),('свіжа зона, дрібніша за ідею',(q.zt>0)&(q.zt<q.B)),('свіжа зона ≥ ТФ ідеї',q.zt>=q.B),('  зона ≥ 4× ТФ ідеї',q.zt>=4*q.B),('вершина ≥ половини ТФ ідеї',q.ob>=q.B/2),('вершина 1/8–1/2 ТФ ідеї',(q.ob<q.B/2)&(q.ob>=q.B/8)),('вершина < 1/8 ТФ ідеї',q.ob<q.B/8),('зона ≥ ТФ ідеї і вершина ≥1/4',(q.zt>=q.B)&(q.ob>=q.B/4)),('  і вже ≥1R',(q.zt>=q.B)&(q.ob>=q.B/4)&(q.pos>=1))):
        a=q[m];
        if len(a)<40: continue
        x=f"{n:34s} n{len(a):6d} повернулись {a.back.mean():.0%} | {st(a.save,a.wk)} | {a.net.mean():+.3f}; спред≤.05R n{(a.cs<=.05).sum()} {a.net[a.cs<=.05].mean():+.3f} | вийти назовсім {st(a.hold,a.wk)}"
        if w=='old': x+=' | '+' '.join(f"{z.save.mean():+.3f}" for _,z in a.groupby(pd.cut(Y[a.index],[0,2015,2019,2022,2027])))
        print(x)
    print('ПОВЕРНЕННЯ ЯК ОКРЕМА УГОДА (стоп за новим дном), чисто');
    for n,m in(('усі',r.cs>0),('після свіжої зони ≥ ТФ ідеї',r.zt>=r.B),('без зони',r.zt==0),('глибокий відкат ≥0.5R',r.dep>=.5),('  і після старшої зони',(r.dep>=.5)&(r.zt>=r.B)),('дно ≤1/8 ТФ ідеї',r.b<=r.B/8),('дно 1/4–1 ТФ ідеї',r.b>=r.B/4)):
        for cap in(.1,):
            a=r[m&(r.cs<=cap)]
            if len(a)>40: print(f"{n:34s} спред≤{cap} n{len(a):6d} | без спреду 1R {st(a.g1,a.wk)} 3R {st(a.g3,a.wk)} 5R {st(a.g5,a.wk)} | чисто {(a.g1-a.cs).mean():+.3f} {(a.g3-a.cs).mean():+.3f} {(a.g5-a.cs).mean():+.3f}")
