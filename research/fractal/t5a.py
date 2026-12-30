import pandas as pd,numpy as np,os,warnings;warnings.filterwarnings('ignore')
st=lambda y,w:f"{y.mean():+.3f}(t{y.sum()/np.sqrt((y.groupby(w).sum()**2).sum()):+.1f})"
def rule(q): return (q.wt30>0)&(q.wt60>0)&(q.mv1440>.3)&(q.pos>.6)
for w in('new','old'):
    if not os.path.exists(f't5_{w}.pkl'): continue
    q=pd.read_pickle(f't5_{w}.pkl');r=pd.read_pickle(f't5c_{w}.pkl');q=q[q.g1.notna()];q['wk']=pd.to_datetime(q.rt).dt.to_period('W').astype(str);r['wk']=pd.to_datetime(r.rt).dt.to_period('W').astype(str);r=r.dropna();Yr=pd.to_datetime(q.rt).dt.year
    parts=(('січ–лис 2026',q.k!='sec'),('грудень, ринки бота',q.k=='sec')) if w=='new' else (('2008–2026, M5 як M1',q.k=='old'),)
    for t,g in parts:
        print('\n###',t)
        for n,m in(('усі',q.g1>-99),('за рухом (просте правило)',rule(q)),('  + попереду нема FVG M15',rule(q)&(q.n15==0)),('  + вхід M1–M3',rule(q)&(q.n15==0)&(q.f<=3)),('  + вхід M5+',rule(q)&(q.n15==0)&(q.f>=5)),('  лонги',rule(q)&(q.n15==0)&(q.sd>0)),('  шорти',rule(q)&(q.n15==0)&(q.sd<0)),('проти руху',(q.wt30<0)&(q.wt60<0)&(q.mv1440<-.3)&(q.pos<.4))):
            for cap in(.1,.05):
                a=q[g&m&(q.cs<=cap)]
                if len(a)<30: continue
                x=f"{n:28s} ≤{cap} n{len(a):6d} до1R {(a.pk>=1).mean():.1%} чисто 1/3/5/10R "+' '.join(st(a[c]-a.cs,a.wk) for c in('g1','g3','g5','g10'))
                if w=='old': x+=' | 5R роки '+' '.join(f"{(z.g5-z.cs).mean():+.2f}" for _,z in a.groupby(pd.cut(Yr[a.index],[0,2015,2019,2022,2027])))
                print(x)
        rr=r if w=='old' else r[(r.k!='sec')==(t[:3]=='січ')]
        for cap in(.1,.05): a=rr[rr.cs<=cap];print(f"ВИПАДКОВИЙ вхід за рухом ≤{cap} n{len(a)} чисто",' '.join(st(a[c]-a.cs,a.wk) for c in('g1','g3','g5','g10')))
        if t[:3]=='січ': a=q[g&rule(q)&(q.n15==0)&(q.cs<=.1)];print('ринки 5R:',(a.g5-a.cs).groupby(a.s).mean().round(2).to_dict())
