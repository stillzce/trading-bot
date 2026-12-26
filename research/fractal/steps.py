"""Вихід «сходинки»: вхід на малому ТФ; те саме дно підтвердилось вище -> ведемо по вищому; вихід на зворотному сетапі ТФ ведення."""
import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X
from month import lm
from valbt import P
from multiprocessing import Pool
LAD=[1,2,3,4,5,6,7,8,9,10,12,15,20,30,45,60,120,240];CO=dict(EURUSD=8e-5,GBPUSD=1e-4,XAUUSD=2.5e-4)
def go(s):
    d=lm(s);B={m:(d if m==1 else X.res(d,m)) for m in X.CHECK};r=X.signals(B,LAD);r=r[(r.blk==0)&~r.sweep.astype(bool)].sort_values(['now','f']).reset_index(drop=True)
    T=(d.index+pd.Timedelta(minutes=1)).values.astype('datetime64[ns]');H,L,C=d.h.values,d.l.values,d.c.values;jn=np.searchsorted(T,r.now.values.astype('datetime64[ns]'));f_=r.f.values;sd_=r.sd.values;sl_=r.sl.values
    def walk(j,sd,e,sl,f,co):
        """j — індекс хвилини входу (закриття)"""
        R=sd*(e-sl);N=min(j+7200,len(C)-1);u=((H[j+1:N+1]-e) if sd>0 else(e-L[j+1:N+1]))/R;v=((L[j+1:N+1]-e) if sd>0 else(e-H[j+1:N+1]))/R;c=sd*(C[j+1:N+1]-e)/R;cs=co*e/R
        if len(u)<5: return None
        z=np.flatnonzero(v<=-1);st=z[0] if len(z) else 10**9;a,b=np.searchsorted(jn,j,side='right'),np.searchsorted(jn,N,side='right')
        res={};sw=lambda i:1.4e-4*e/R/1440*1.4*i
        pk=max(u[:min(st,len(u)-1)+1].max(),0) if st>0 else 0
        for nm in('S','Sbe','Strail','Slow'):
            m=f;stop=-1.;out=None;last=0
            for q in range(a,b):
                i=jn[q]-j-1
                w=np.flatnonzero(v[last:i+1]<=stop)
                if len(w): out=stop;k=last+w[0];break
                last=i+1
                if sd_[q]==sd:
                    if f_[q]>m and sd*(sl_[q]-sl)>=-.15*R and f_[q]<=4*m+1:   # підтвердилось вище (той самий чи вищий мінімум)
                        m=f_[q]
                        if nm=='Sbe' and m>=3*f: stop=max(stop,0.)
                        if nm=='Strail': stop=max(stop,sd*(sl_[q]-e)/R)
                else:
                    lim=m if nm!='Slow' else max([g for g in LAD if g<m] or [m])
                    if f_[q]>=lim: out=c[min(i,len(c)-1)];k=i;break
            if out is None:
                w=np.flatnonzero(v[last:]<=stop)
                if len(w): out=stop;k=last+w[0]
                else: out=c[-1];k=len(c)-1
            res[nm]=out-cs-sw(k);res[nm+'m']=m
        for g in(1,3):
            w=np.flatnonzero(u>=g);res[f'{g}R']=(g if len(w) and w[0]<st else -1. if st<10**9 else c[-1])-cs
        # фіксовано: зворотний сетап того ж ТФ, що й вхід
        out=None
        for q in range(a,b):
            i=jn[q]-j-1
            if st<=i: break
            if sd_[q]!=sd and f_[q]>=f: out=c[min(i,len(c)-1)];break
        res['fix']=(out if out is not None else(-1. if st<10**9 else c[-1]))-cs;return dict(res,peak=pk,cs=cs)
    A=[];Q=[];g=np.random.default_rng(5);hr=pd.DatetimeIndex(d.index).hour.values;ok=np.flatnonzero((hr>=8)&(hr<=22));ok=ok[(ok>3000)&(ok<len(C)-300)]
    for x,j in zip(r.itertuples(),jn):
        if x.f>30 or not 8<=x.now.hour<=22: continue
        R=abs(x.e-x.sl)
        if CO[s]*x.e/R>.5: continue
        y=walk(j,x.sd,x.e,x.sl,x.f,CO[s])
        if y: A.append(dict(y,s=s,f=x.f,now=x.now))
        for _ in range(3):
            j2=int(g.choice(ok));s2=int(g.choice([1,-1]));e=C[j2];y=walk(j2,s2,e,e-s2*R/x.e*e,x.f,CO[s])
            if y: Q.append(dict(y,s=s,f=x.f,now=d.index[j2]))
    return pd.DataFrame(A),pd.DataFrame(Q)
if __name__=='__main__':
    with Pool(2) as p: o=p.map(go,list(CO),chunksize=1)
    a,b=(pd.concat([x[i] for x in o],ignore_index=True) for i in(0,1));a.to_pickle('steps_a.pkl');b.to_pickle('steps_b.pkl')
    K={'S':'сходинки','Sbe':'сходинки + БУ на 3-кратному ТФ','Strail':'сходинки + стоп під нове дно','Slow':'сходинки, вихід на ТФ нижче','fix':'зворотний на ТФ входу','1R':'ціль 1R','3R':'ціль 3R'}
    for t,w in(('M1–M2',lambda q:q.f<=2),('M3–M10',lambda q:q.f.between(3,10)),('M12–M30',lambda q:q.f>=12),('усі',lambda q:q.f>0)):
        x,y=a[w(a)],b[w(b)];print(f'== вхід {t}: угод {len(x)}, пік {x.peak.mean():.2f} проти {y.peak.mean():.2f}')
        for k,n in K.items():
            z=(x[k].mean()-y[k].mean())/np.sqrt(x[k].var()/len(x)+y[k].var()/len(y));g=x[k]+x.cs;print(f"   {n:34s} сер {x[k].mean():+.2f}R PF {P(x[k]):.2f} (без спреду {P(g):.2f}) | монетка {y[k].mean():+.2f}R PF {P(y[k]):.2f} (без спреду {P(y[k]+y.cs):.2f}) | різниця t={z:+.1f} | ≥5R {(g>=5).mean():.1%} ≥10R {(g>=10).mean():.1%} макс {g.max():.0f}R | взято піку {g.clip(lower=0).sum()/x.peak.sum():.0%}")
    x=a[a.f<=10];x=x.assign(h=x.now.dt.to_period('Q'));print(x.groupby('h')[['S','Strail','cs']].mean().round(2).to_string());print(a.groupby('s')[['S','Strail','peak']].mean().round(2).to_string());print('до якого ТФ дійшли',a.Sm.value_counts(normalize=True).sort_index().round(2).to_dict())
