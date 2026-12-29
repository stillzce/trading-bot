# «око»: сирий графік перед входом (3 масштаби) → випадкові згортки (ROCKET) → ridge; вчимось до 2016, налаштовуємо 2017–18, тест 2019+
import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings,time;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
Q=pd.read_pickle('htf.pkl')[['s','f','now','sd','e','sl','peak','cs','r1','r3','r5']];W=96
def one(s):
    q=Q[Q.s==s].reset_index(drop=True);d,_=get(s);d=d[~d.index.duplicated()].sort_index();A=np.zeros((len(q),9,W),np.float32);ok=np.ones(len(q),bool);BB={}
    for f,ix in q.groupby('f').groups.items():
        for z,m in enumerate((f,min(f*4,1440),1440 if f<240 else 1440)):
            if m not in BB: BB[m]=d if m==5 else X.res(d,m)
            b=BB[m];en=(b.index+pd.Timedelta(minutes=int(m))).values;i=np.searchsorted(en,q.now.values[ix],side='right');g=i>=W;ok[ix[~g]]=False;w=np.maximum(i,W)[:,None]-W+np.arange(W)
            sd=q.sd.values[ix][:,None];e=q.e.values[ix][:,None];c=sd*(b.c.values[w]-e);hi=b.h.values[w];lo=b.l.values[w];h=np.where(sd>0,hi-e,e-lo);l=np.where(sd>0,lo-e,e-hi)
            sc=(hi-lo).mean(1,keepdims=True)+1e-12;A[ix,3*z],A[ix,3*z+1],A[ix,3*z+2]=c/sc,h/sc,l/sc
    return q[ok],A[ok]
if __name__=='__main__':
    with Pool(2) as p: r=p.map(one,sorted(Q.s.unique()),chunksize=1)
    q=pd.concat([a for a,_ in r],ignore_index=True);A=np.concatenate([b for _,b in r]);del r;print(A.shape,flush=True)
    A=np.clip(A,-60,60);rng=np.random.default_rng(1);F=np.empty((n:=len(q),3*45*8*3),np.float32);nf=0;t0=time.time()
    for z in range(3):
        V=A[:,3*z:3*z+3].reshape(n,3,W);U=np.concatenate([V[:,:1],V[:,1:2]-V[:,:1],V[:,:1]-V[:,2:3]],1)      # закриття, верхній хвіст, нижній хвіст
        for g in range(45):
            dil=int(2**rng.uniform(0,3.4));K=9;m=8;T=W-(K-1)*dil
            if T<8: dil=8;T=W-64
            w=rng.normal(size=(m,3*K)).astype(np.float32);w[:,:K]-=w[:,:K].mean(1,keepdims=True)
            ix=np.arange(T)[:,None]+dil*np.arange(K);st=2 if T>40 else 1;ix=ix[::st];bi=None;ou=[]
            for a in range(0,n,8000):
                S=U[a:a+8000][:,:,ix].transpose(0,2,1,3).reshape(-1,len(ix),3*K);o=S@w.T
                if bi is None: bi=np.quantile(o.reshape(-1,m)[::7],rng.uniform(.1,.9),axis=0)
                ou.append(np.concatenate([(o>bi).mean(1),o.max(1),o[:,-1]],1).astype(np.float32))
            ou=np.concatenate(ou);F[:,nf:nf+ou.shape[1]]=ou;nf+=ou.shape[1]
            if time.time()-t0>400: break
    F=F[:,:nf];del A,V,U,ou;print(F.shape,round(time.time()-t0),flush=True)
    Y=q.now.dt.year.values;tr=Y<=2016;va=(Y>2016)&(Y<=2018);te=Y>=2019;tri=np.flatnonzero(tr);mu,sdv=F[tri[::3]].mean(0),F[tri[::3]].std(0)+1e-6
    for a in range(0,n,8000): F[a:a+8000]=np.clip((F[a:a+8000]-mu)/sdv,-5,5)
    from sklearn.metrics import roc_auc_score as AU
    from scipy.linalg import eigh
    G=sum((F[tri[a:a+8000]].T@F[tri[a:a+8000]]).astype(np.float64) for a in range(0,len(tri),8000));ev,E=eigh(G);wk=q.now.dt.to_period('W').astype(str).values
    for n_,yy in(('≥1R',(q.peak>=1).values*1.),('≥3R',(q.peak>=3).values*1.),('≥5R',(q.peak>=5).values*1.)):
        dy=((yy-yy[tr].mean())*tr).astype(np.float32);b=E.T@(F.T@dy);best=max(((AU(yy[va],(F@(E@(b/(ev+l))).astype(np.float32))[va]),l) for l in(1e3,1e4,1e5,1e6,1e7)));p=F@(E@(b/(ev+best[1]))).astype(np.float32)
        print(f'{n_}: AUC навчання {AU(yy[tr],p[tr]):.3f}, 17–18 {best[0]:.3f} (λ {best[1]:.0e}), ТЕСТ 2019+ {AU(yy[te],p[te]):.3f}')
        for sh in(.5,.1,.02):
            th=np.quantile(p[va],1-sh);k=te&(p>=th);v=k&(q.cs.values<=.1);print(f"   топ {sh:.0%}: n{k.sum()} {n_} {yy[k].mean():.1%} проти {yy[te].mean():.1%} | "+' '.join(f'{y0}–{y1}: {yy[k&(Y>=y0)&(Y<=y1)].mean():.1%}' for y0,y1 in((2019,2020),(2021,2022),(2023,2024),(2025,2026)))+f" | спред≤0.1 n{v.sum()} чисто 1R {(q.r1-q.cs)[v].mean():+.3f} 3R {(q.r3-q.cs)[v].mean():+.3f} 5R {(q.r5-q.cs)[v].mean():+.3f}")
        q['p'+n_]=p
    q.to_pickle('eye.pkl')
