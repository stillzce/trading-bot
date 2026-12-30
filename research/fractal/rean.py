import sys,numpy as np,pandas as pd,os
for fn in('new','old'):
    if not os.path.exists(f'reent_{fn}.pkl'): continue
    q=pd.read_pickle(f'reent_{fn}.pkl');q['wk']=pd.to_datetime(q.now).dt.to_period('W').astype(str);q['grp']=np.where(q.k=='sec','секунди, грудень',np.where(q.k=='old','23 ринки 2008–2026, вхід M15+, перезахід M5+','22 ринки 2026, вхід M5+, перезахід M1+'))
    st=lambda a,x,c:(lambda y:f"{y.mean():+.3f}(t{y.sum()/np.sqrt((y.groupby(a.wk).sum()**2).sum()):+.1f})")(a[x]-a[c]) if len(a)>5 else '—'
    for g,G in q.groupby('grp'):
        print('\n#####',g,len(G))
        for lab,m in(('усі',G.fr>=0),('свіжа закрита зона',G.fr==1),('зона формується',(G.fo==1)),('  формується, свіжої закритої нема',(G.fo==1)&(G.fr==0)),('жодної',(G.fo==0)&(G.fr==0))):
            a=G[m];A=a[a.cs<=.1];r=a[a.rf.notna()];B=r[r.rc<=.1];C=r[r.oc<=.1];B2=r[r.rc<=.2]
            if len(A)<20: continue
            print(f"{lab:36s} n{len(a)} | спред≤0.1: n{len(A)} до1R {(A.a1>0).mean():.1%} відкат {A.pull.mean():.0%} | одразу 1/3/5R {st(A,'a1','cs')} {st(A,'a3','cs')} {st(A,'a5','cs')} | перезахід новий стоп n{len(B)} {st(B,'b1','rc')} {st(B,'b3','rc')} {st(B,'b5','rc')} | ≤0.2 n{len(B2)} {st(B2,'b1','rc')} {st(B2,'b3','rc')} {st(B2,'b5','rc')} | старий стоп n{len(C)} {st(C,'c1','oc')} {st(C,'c3','oc')} {st(C,'c5','oc')}")
