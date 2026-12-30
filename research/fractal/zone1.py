# свіжа (ніким не торкана до цього руху) старша FVG над входом: наскільки частіше відкат і чи доходить
import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from exl import get
from ms2 import load
Q=pd.read_pickle('htf.pkl')[['s','f','now','sd','e','sl','cs','peak']].rename(columns={'peak':'pk'}).assign(k='old');H=pd.read_pickle('his.pkl');H=H[H.k!='sec'];H=H.assign(cs=np.where(H.s.isin(['BTC','ETH','SOL']),1e-3,1e-4)*H.e/H.R)[['s','f','now','sd','e','sl','cs','pk','k']]
def zones(d,m,st,te):
    b=d if m==st else X.res(d,m);en=(b.index+pd.Timedelta(minutes=m)).values;o={}
    for sd in(1,-1):
        h,l,c=(b.h.values,b.l.values,b.c.values) if sd>0 else (-b.l.values,-b.h.values,-b.c.values);k=np.flatnonzero(h[2:]<l[:-2])+2;o[sd]=(np.searchsorted(te,en[k],side='left')+1,h[k],l[k-2])      # бар, з якого зона жива; ближній і дальній край
    return o,b,en
def one(a):
    k,s=a
    if k=='old': d,_=get(s);d=d[~d.index.duplicated()].sort_index();st=5;q=Q[Q.s==s]
    else: d=load(k,s);st=1;q=H[(H.k==k)&(H.s==s)]
    q=q.reset_index(drop=True);te=(d.index+pd.Timedelta(minutes=st)).values;h,l,c=d.h.values,d.l.values,d.c.values;j=np.searchsorted(te,q.now.values,side='right');R=(q.e-q.sl).abs().values;n=len(d)
    ZZ={m:zones(d,m,st,te)[0] for m in(15,30,60)};CL={m:(lambda b:(np.searchsorted(te,(b.index+pd.Timedelta(minutes=m)).values,side='left')+1,b.c.values))(X.res(d,m)) for m in(15,30,60)};out=[]
    for i in range(len(q)):
        J,sd,e,r=j[i],q.sd[i],q.e[i],R[i]
        if J<3000 or J>n-60: out.append([np.nan]*13);continue
        A=h if sd>0 else -l;B=l if sd>0 else -h;E=sd*e;w=min(max(30*int(q.f[i])//st,60),2000);x=B[J-w:J];hit=np.flatnonzero(x<=sd*q.sl[i]+.05*r);jb=J-w+(hit[-1] if len(hit) else np.argmin(x));row=[]
        for m in(15,30,60):
            f0,lo,hi=ZZ[m][sd];b=np.searchsorted(f0,J,side='right');best=(np.inf,0,0,0);ce,cc=CL[m]
            for z in range(b-1,max(b-60,-1),-1):
                if hi[z]<=E+.05*r or lo[z]>E+1.5*r: continue
                k0,k1=np.searchsorted(ce,[f0[z],J],side='right')
                if k1>k0 and (sd*cc[k0:k1]).max()>hi[z]: continue                 # уже закрита тілом
                t=f0[z];touched=A[t:jb].max()>=lo[z] if jb>t else False;dist=max((lo[z]-E)/r,0)
                if dist<best[0]: best=(dist,0 if touched else 1,(hi[z]-E)/r,(J-t)*st/m)
            row+=list(best)
        u=(A[J:J+2000]-E)/r;v=(B[J:J+2000]-E)/r;f=lambda y:(lambda t:t[0] if len(t) else 9**9)(np.flatnonzero(y));row.append(1. if f(u>=.5)<f(v<=-.5) else 0.);out.append(row)
    N=[f'{p}{m}' for m in(15,30,60) for p in('d','fr','far','age')]+['half'];r=pd.concat([q,pd.DataFrame(out,columns=N)],axis=1);print(s,len(r),flush=True);return r
if __name__=='__main__':
    K=[('old',s) for s in sorted(Q.s.unique())]+[tuple(x) for x in H[['k','s']].drop_duplicates().values]
    with Pool(2) as p: r=pd.concat(p.map(one,K,chunksize=1),ignore_index=True)
    r.to_pickle('zone1.pkl');r['y']=(r.pk>=1)*1.;r['y3']=(r.pk>=3)*1.;r['g5']=np.where(r.pk>=5,5,-1.);r['wk']=r.now.dt.to_period('W').astype(str);r=r[r.half.notna()]
    def T(a,b,c): z=pd.concat([(a[c]-a[c].mean()).groupby(a.wk).sum()/len(a),-(b[c]-b[c].mean()).groupby(b.wk).sum()/len(b)]).groupby(level=0).sum();return (a[c].mean()-b[c].mean())/np.sqrt((z**2).sum())
    Y=r.now.dt.year
    for t,g in(('23 РИНКИ 2008–2026, вхід M5+',r.k=='old'),('  2008–2017',(r.k=='old')&(Y<2018)),('  2018–2026',(r.k=='old')&(Y>=2018)),('22 РИНКИ 2026, вхід M1–M3',(r.k!='old')&(r.f<=3)),('22 РИНКИ 2026, вхід M5+',(r.k!='old')&(r.f>=5)),('  лише золото 2026',(r.k!='old')&r.s.isin(['XAUUSD','PAXG','XAUT']))):
        q=r[g];fr30=(q.fr30==1)&(q.d30<=.3)&(q.far30>=.3);anyfr=((q.fr15==1)&(q.d15<=.3)&(q.far15>=.3))|fr30|((q.fr60==1)&(q.d60<=.3)&(q.far60>=.3))
        G={'свіжа M30 впритул (≤0.3R)':fr30,'  і ціна вже в ній':fr30&(q.d30==0),'  і зона молода (≤10 свічок M30)':fr30&(q.age30<=10),'  і зона велика (≥1R)':fr30&(q.far30>=1),'свіжа M15':(q.fr15==1)&(q.d15<=.3)&(q.far15>=.3),'свіжа H1':(q.fr60==1)&(q.d60<=.3)&(q.far60>=.3),'вже торкана M30 впритул':(q.fr30==0)&(q.d30<=.3),'свіжа M30 далі, 0.3–1R':(q.fr30==1)&(q.d30>.3)&(q.d30<=1),'чисто до 1.5R (M15, M30, H1)':(q.d15==np.inf)&(q.d30==np.inf)&(q.d60==np.inf)}
        print(f"\n{t}: усі n{len(q)} | +0.5R раніше за −0.5R {q.half.mean():.1%} | до1R {q.y.mean():.1%} | до3R {q.y3.mean():.1%}")
        for n,m in G.items():
            a,b=q[m],q[~m]
            if len(a)>80: print(f"{n:36s} n{len(a):6d} | +0.5 раніше −0.5: {a.half.mean():.1%} t{T(a,b,'half'):+.1f} | до1R {a.y.mean():.1%} t{T(a,b,'y'):+.1f} | до3R {a.y3.mean():.1%} t{T(a,b,'y3'):+.1f} | 5R {a.g5.mean()-b.g5.mean():+.2f}")
