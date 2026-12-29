# «пізній вхід»: сетап K хв жодного разу не дав +0.1R і стоп цілий → вхід на відкритті, стоп той самий. Монетка: випадковий час тієї ж історії, та сама година й бік, стоп у тих самих одиницях волатильності
import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from exl import get
from ms2 import load
Q=pd.read_pickle('htf.pkl')[['s','f','now','sd','e','sl','cs']].assign(k='old');H=pd.read_pickle('his.pkl');H=H[H.k!='sec']
H=H.assign(cs=np.where(H.s.isin(['BTC','ETH','SOL']),6e-4,1e-4)*H.e/H.R)[['s','f','now','sd','e','sl','cs','k']]
def sim(d,st,j,sd,e,R,cs,tag):
    H_,L_,O_=d.h.values,d.l.values,d.o.values;N=len(O_);out=[]
    for i in range(len(j)):
        a=j[i];s=sd[i]
        if a<0 or a+400>=N: continue
        E,r=s*e[i],R[i];n=min(a+int(14*1440/st),N);A=H_ if s>0 else -L_;B=L_ if s>0 else -H_
        u=(A[a:n]-E)/r;v=(B[a:n]-E)/r;x=np.flatnonzero(v<=-1);z=x[0] if len(x) else 10**9
        for K in(0,15,30,60):
            k=K//st
            if k and (z<k or u[:k].max()>=.1): continue
            en=(s*O_[a+k]-E)/r;q=en+1
            if q<.15 or(K==0 and abs(en)>.3): continue
            o=[]
            for T in(1,3,5):
                t=np.flatnonzero(u[k:]>=en+T*q);t=t[0]+k if len(t) else 10**9
                g=T if t<z else((min(-1,(s*O_[a+z]-E)/r)-en)/q if z<10**9 else((s*O_[n-1]-E)/r-en)/q)
                days=(min(t,z,n-a-1)-k)*st/1440;o.append(g-1e-4*e[i]/r/q*days*.7)
            out.append((i,K,cs[i]/q,*o))
    return pd.DataFrame(out,columns='i K cs g1 g3 g5'.split()).assign(tag=tag)
def one(a):
    k,s=a
    if k=='old': d,_=get(s);d=d[~d.index.duplicated()].sort_index();st=5;q=Q[Q.s==s]
    else: d=load(k,s);st=1;q=H[(H.k==k)&(H.s==s)]
    q=q.reset_index(drop=True);te=(d.index+pd.Timedelta(minutes=st)).values;j=np.searchsorted(te,q.now.values,side='right');R=(q.e-q.sl).abs().values;sd=q.sd.values
    vol=(d.h-d.l).rolling(1440//st,min_periods=50).mean().values;N=len(d);A=[sim(d,st,j,sd,q.e.values,R,q.cs.values,'сетап').assign(f=lambda z:q.f.values[z.i])]
    rng=np.random.default_rng(3);hr=d.index.hour.values;by={h:np.flatnonzero(hr==h) for h in range(24)}
    for _ in range(3):
        jj=np.array([rng.choice(by[h]) if len(by[h]) else 0 for h in q.now.dt.hour.values]);jj=np.clip(jj,2000,N-500);ok=np.minimum(j,N-1);RR=R*vol[jj-1]/vol[ok-1]
        e=d.o.values[jj];A.append(sim(d,st,jj,sd,e,RR,q.cs.values*0+(q.cs.values*R/q.e.values)*e/RR,'монетка').assign(f=lambda z:q.f.values[z.i],jj=lambda z:d.index.values[jj[z.i]]))
    r=pd.concat(A,ignore_index=True);r['now']=q.now.values[r.i];r.loc[r.tag=='монетка','now']=r.jj;r['s'],r['k']=s,k;return r.drop(columns='jj')
if __name__=='__main__':
    Ks=[('old',s) for s in sorted(Q.s.unique())]+[tuple(x) for x in H[['k','s']].drop_duplicates().values]
    with Pool(1) as p: r=pd.concat(p.map(one,Ks,chunksize=1),ignore_index=True)
    r['wk']=r.now.dt.to_period('W').astype(str);r.to_pickle('late2.pkl');Y=r.now.dt.year;P=[Y<=2015,Y.between(2016,2019),Y.between(2020,2022),Y>=2023]
    def se(a,c): m=a[c].mean();w=(a[c]-m).groupby(a.wk).sum();return m,np.sqrt((w**2).sum())/len(a)
    for nm,g in(('23 РИНКИ 2008–2026',r.k=='old'),('НОВІ: 22 ринки 2026, вхід M1+',r.k!='old'),('  з них M1–M3',(r.k!='old')&(r.f<=3)),('  з них M5+',(r.k!='old')&(r.f>=5))):
        print('\n'+nm)
        for c in(.1,.05):
            for K in(0,15,30,60):
                o=''
                b=r[g&(r.K==K)&(r.cs<=c)];S,M=b[b.tag=='сетап'],b[b.tag=='монетка']
                if len(S)<100: continue
                for x in('g3','g5'):
                    m,s1=se(S,x);m2,s2=se(M,x);o+=f" | {x} сетап {m:+.3f} монетка {m2:+.3f} різн t{(m-m2)/np.hypot(s1,s2):+.1f} чисто {m-S.cs.mean():+.3f}"
                if 'old'in set(S.k): o+=' | чисто g5 періоди '+' '.join(f"{(S.g5-S.cs)[p[S.index]].mean():+.2f}" for p in P)
                print(f"спред≤{c} чекали {K:2d}хв n{len(S):6d}{o}")
