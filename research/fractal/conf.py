import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from month import lm
from multiprocessing import Pool
def first(h,l,j,e,R,sd,cs,H=8000):
    hh,ll=h[j:j+H],l[j:j+H];up,dn=((hh-e)/R,(ll-e)/R) if sd>0 else ((e-ll)/R,(e-hh)/R);s=np.flatnonzero(dn<=-1);op=not len(s);s=s[0] if len(s) else len(up);pk=max(up[:s].max(),0) if s else 0.
    return pk,op
def vol(c,n): return pd.Series(np.abs(np.diff(c,prepend=c[0]))).rolling(n,min_periods=n//3).mean().shift(1).values
def ctl(h,l,c,v,x,base,rng,n):   # такий самий різкий рух за f, але без сетапу
    out=[]
    return out
def long(s):
    q=Q0[Q0.s==s];d,_=get(s);d=d[~d.index.duplicated()].sort_index();h,l,c=(d[k].values for k in'hlc');te=(d.index+pd.Timedelta(minutes=5)).values;v=vol(c,288)
    j=np.searchsorted(te,q.now.values,side='right');w=np.maximum(q.f.values//5,1);ok=(j>400)&(j<len(c)-10);q=q[ok].copy();j,w=j[ok],w[ok]
    mv=(c[j-1]-c[np.maximum(j-1-w,0)]);q['cf']=q.sd*mv/v[j-1]/np.sqrt(w);q['Rv']=(q.e-q.sl).abs()/v[j-1]
    rng=np.random.default_rng(1);C=[];g={}                                   # контроль: без сетапу, той самий різкий рух
    for k in(1,3,6,12,48):
        z=np.full(len(c),np.nan);z[k:]=(c[k:]-c[:-k])/v[k:]/k**.5;g[k]=z
    for f,r,x,sd,cs in zip(w[::4],q.Rv.values[::4],q.cf.values[::4],q.sd.values[::4],q.cs.values[::4]):
        k=min(g,key=lambda a:abs(a-f));i=rng.integers(400,len(c)-3000,60);z=sd*g[k][i];m=np.flatnonzero(np.abs(z-x)<.15*max(abs(x),1))
        if not len(m) or not np.isfinite(x): continue
        i=i[m[0]]+1;R=r*v[i-1]
        if R>0: pk,op=first(h,l,i,c[i-1],R,sd,cs);C.append((s,d.index[i-1],sd,x,pk,cs,1))
    q['ctl']=0;return pd.concat([q.rename(columns={'peak':'pk'})[['s','now','f','sd','cf','pk','cs','ctl','r1','r3','r5']],pd.DataFrame(C,columns=['s','now','sd','cf','pk','cs','ctl'])])
def m1(s):
    d=lm(s);d=d[(d.index>='2026-01-01')&(d.index<'2026-12-01')];d=d[~d.index.duplicated()];B={m:X.res(d,m) if m>1 else d for m in X.CHECK};r=X.signals(B,[m for m in X.ENTRY if m in B]);r=r[(r.blk==0)&~r.sweep.astype(bool)].sort_values(['now','f'],ascending=[True,False]);h,l,c=(d[k].values for k in'hlc');te=(d.index+pd.Timedelta(minutes=1)).values;v=vol(c,1440);La={1:[],-1:[]};o=[]
    for x in r.itertuples():
        t=np.datetime64(x.now);j=int(np.searchsorted(te,t,side='right'));R=abs(x.e-x.sl);a=La[x.sd]
        if j<1500 or j>len(c)-300 or any(abs(y-x.sl)<.25*R and t-u<np.timedelta64(48,'h') for y,u in a[-30:]): continue
        a.append((x.sl,t));pk,op=first(h,l,j,x.e,R,x.sd,0,20000);F=int(x.f);o.append(dict(s=s,now=x.now,f=F,sd=x.sd,cf=x.sd*(c[j-1]-c[j-1-F])/v[j-1]/F**.5,pk=pk,cs=X.COST.get(s,1e-4)*x.e/R,ctl=0))
    return pd.DataFrame(o)
Q0=pd.read_pickle('htf.pkl')[['s','f','now','sd','e','sl','peak','cs','r1','r3','r5']]
def show(n,q,G=(1,3,5)):
    q=q[np.isfinite(q.cf)];print('\n'+n)
    for a,b in((-9,.5),(.5,1),(1,1.5),(1.5,2.5),(2.5,4),(4,99)):
        A=q[(q.cf>a)&(q.cf<=b)&(q.ctl==0)];C=q[(q.cf>a)&(q.cf<=b)&(q.ctl==1)]
        if len(A)<40: continue
        net=[f'{G_}R {np.where(A.pk>=G_,G_,-1).mean()-A.cs.mean():+.3f}' for G_ in G];print(f'сила {a:>4}–{b:<4} n{len(A):6d} ≥1R {(A.pk>=1).mean():.1%} ≥3R {(A.pk>=3).mean():.1%} ≥5R {(A.pk>=5).mean():.1%} спред {A.cs.median():.2f}',*net,f'| без сетапу n{len(C)} ≥1R {(C.pk>=1).mean():.1%} ≥5R {(C.pk>=5).mean():.1%}' if len(C)>40 else '')
if __name__=='__main__':
    with Pool(2) as p: a=pd.concat(p.map(long,sorted(Q0.s.unique()),chunksize=1),ignore_index=True);b=pd.concat(p.map(m1,['EURUSD','GBPUSD','XAUUSD'],chunksize=1),ignore_index=True)
    a.to_pickle('conf_a.pkl');b.to_pickle('conf_b.pkl');y=a.now.dt.year
    for n,m in(('2008–2015',y<=2015),('2016–2020',y.between(2016,2020)),('2021–2023',y.between(2021,2023)),('2024–2026',y>=2024)): show(n,a[m])
    show('M1+ євро, фунт, золото, січень–листопад 2026',b);show('  спред ≤0.1R',b[b.cs<=.1])
