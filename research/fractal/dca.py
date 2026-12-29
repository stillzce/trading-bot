import numpy as np,pandas as pd,sys,warnings;warnings.filterwarnings('ignore')
sys.path[:0]=['/home/claude/wtf'];import fractal as X
q=pd.read_pickle('flow4.pkl');T=q[(q.g=='tradfi')&(q.a<=.3)].sort_values('t').copy();print(len(T))
H=20000
def first(m): i=np.flatnonzero(m);return i[0] if len(i) else 10**9
def run(hi,lo,cl,lv,sz,st,tg,c):
    """лімітки на рівнях lv (R), розміри sz, спільний стоп st і ціль tg; у межах хвилини спершу гірше"""
    F=[-1 if v==0 else first(lo<=v) for v in lv];S=first(lo<=st);G=first(hi>=tg)
    f=[(v,z) for v,z,k in zip(lv,sz,F) if k<G or k==-1]
    if not f: return 0.,0
    if G<S: return sum(z*(tg-v)-z*c for v,z in f),len(f)
    e=st if S<10**9 else cl[-1];return sum(z*(e-v)-z*c for v,z in f),len(f)
def pyr(hi,lo,cl,adds,tg,c,be):
    """докупка в плюс: на рівнях adds по 1, стоп усіх переносимо так, щоб гірше −1R не було"""
    pos=[0.];st=-1.;k=0;n=len(hi)
    for a in list(adds)+[tg]:
        s=first(lo[k:]<=st);g=first(hi[k:]>=a)
        if s<=g: e=st if s<10**9 else cl[-1];return sum(e-p-c for p in pos)
        k+=g
        if a==tg: return sum(tg-p-c for p in pos)
        pos.append(a);st=max(st,(sum(pos)-1)/len(pos)) if not be else a-1
def nostop(hi,lo,cl,step,mx,c):
    """класичний DCA без стопа: докупка кожні step R вниз, вихід на середня+1R"""
    pos=[0.];k=0;w=0
    while True:
        av=np.mean(pos);g=first(hi[k:]>=av+1);d=first(lo[k:]<=-step*len(pos)) if len(pos)<mx else 10**9
        if d<=g and d<10**9: k+=d;pos.append(-step*len(pos));continue
        if g<10**9: w=min(w,sum(lo[k:k+g+1].min()-p for p in pos));return len(pos)*(1-c),w,len(pos)
        w=min(w,sum(lo[k:].min()-p for p in pos));return sum(cl[-1]-p-c for p in pos),w,len(pos)
O=[]
for s,x in T.groupby('s'):
    z=np.load(f'flow/{s}.npz');ix=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True));d=pd.DataFrame({k:z[k] for k in'thlc'},index=ix);d=d[~d.index.duplicated()].sort_index();d=d[d.index.dayofweek<5];t,h,l,c=(d[k].values for k in'thlc')
    for y in x.itertuples():
        j=int(np.searchsorted(t,y.t));e=c[j-1];hh,ll,cc=h[j:j+H],l[j:j+H],c[j:j+H]
        if y.sd>0: hi,lo,cl=(hh/e-1)/y.R,(ll/e-1)/y.R,(cc/e-1)/y.R
        else: hi,lo,cl=(1-ll/e)/y.R,(1-hh/e)/y.R,(1-cc/e)/y.R
        k=y.cost;r=dict(t=y.t,s=s,tr=y.tr,day=y.day)
        r['звичайна'],_=run(hi,lo,cl,[0],[1],-1,5,k)
        r['3 частини до стопа'],r['n']=run(hi,lo,cl,[0,-1/3,-2/3],[.5]*3,-1,5,k)
        r['2 частини: 0 і −0.5'],_=run(hi,lo,cl,[0,-.5],[2/3]*2,-1,5,k)
        r['лише лімітка −0.5'],_=run(hi,lo,cl,[-.5],[2],-1,5,k)
        r['докупка в плюс +1'],r['докупка в плюс +1,+2']=pyr(hi,lo,cl,[1],5,k,0),pyr(hi,lo,cl,[1,2],5,k,0)
        r['докупка +2'],r['докупка +1, ціль 10']=pyr(hi,lo,cl,[2],5,k,0),pyr(hi,lo,cl,[1],10,k,0);r['звичайна ціль 10'],_=run(hi,lo,cl,[0],[1],-1,10,k)
        r['ns'],r['nsw'],r['nsn']=nostop(hi,lo,cl,1,5,k);O.append(r)
O=pd.DataFrame(O).sort_values('t');O.to_pickle('dca.pkl')
def cl_t(r,d): a=pd.Series(np.asarray(r)).groupby(np.asarray(d)).agg(['sum','count']);m=np.mean(r);return m/(np.sqrt(((a['sum']-m*a['count'])**2).sum())/len(r))
def rep(n,r,D):
    e=np.r_[1,np.cumprod(1+.005*r)];return f'{r.mean():+.3f} t{cl_t(r,D.day):.1f} плюс {(r>0).mean():.0%} ${1000*e[-1]:,.0f} проc {(1-e/np.maximum.accumulate(e)).max():.0%}'
for n in [c for c in O if c not in('t','s','tr','day','n','ns','nsw','nsn')]: print(f'{n:26s} пошук',rep(n,O[n][O.tr].values,O[O.tr]),'| ПЕРЕВ',rep(n,O[n][~O.tr].values,O[~O.tr]))
b=O.ns;print('без стопа (до 5 докупок): угод у плюс',f'{(b>0).mean():.1%}','сер',round(b.mean(),2),'найгірша',round(b.min(),1),'найгірша просадка в позиції',round(O.nsw.min(),1),'частка з просадкою гірше −10R',f'{(O.nsw<=-10).mean():.1%}','5 докупок',f'{(O.nsn==5).mean():.1%}','сума',round(b.sum()),'перев',round(b[~O.tr].mean(),2),'t',round(cl_t(b[~O.tr],O.day[~O.tr]),1))
print('на 1R ризику: сер/|найгірша|',round(b.mean()/-O.nsw.min(),4));print('дійшли до −1/3:',f'{(O.n>=2).mean():.0%}','до −2/3',f'{(O.n>=3).mean():.0%}')
