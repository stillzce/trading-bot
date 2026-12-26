import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X
from exl import get,COST,N
from month import lm
from multiprocessing import Pool
def feats(q,d,ST,co):
    q=q.sort_values('now').reset_index(drop=True);n=q.now.values.astype('datetime64[ns]');sd=q.sd.values;e=q.e.values;sl=q.sl.values;R=np.abs(e-sl);T=(d.index+pd.Timedelta(minutes=ST)).values.astype('datetime64[ns]');H,L,C=d.h.values,d.l.values,d.c.values;j=np.searchsorted(T,n,side='right');Z={}
    # результат: пік до стопа, ціль 5R/10R
    HZ=int(2000*5/ST);o=np.full((len(q),4),np.nan)
    for i in range(len(q)):
        a,b=j[i],min(j[i]+HZ,len(C))
        if b-a<5: continue
        u=((H[a:b]-e[i]) if sd[i]>0 else(e[i]-L[a:b]))/R[i];v=((L[a:b]-e[i]) if sd[i]>0 else(e[i]-H[a:b]))/R[i];z=np.flatnonzero(v<=-1);st=z[0] if len(z) else 10**9;last=sd[i]*(C[b-1]-e[i])/R[i]
        def h(k): w=np.flatnonzero(u>=k);return float(k) if len(w) and w[0]<st else(-1. if st<10**9 else min(last,k))
        o[i]=(u[:min(st,len(u))].max() if st>0 else 0,h(3),h(5),h(10))
    Z['peak'],Z['g3'],Z['g5'],Z['g10']=o.T
    # день / тиждень / азія
    D=d.resample('1D').agg(X.AG).dropna();De=D.index.values.astype('datetime64[ns]')+np.timedelta64(1,'D');k=np.maximum(np.searchsorted(De,n,side='right')-1,0);ad=(D.h-D.l).rolling(14,min_periods=5).mean().values[k]
    m=lambda lo,hi:np.where(sd>0,lo,hi)                       # рівень під нами (для лонга — мінімум)
    ext=sl;back=lambda lv:(sd*(ext-lv)<0)&(sd*(e-lv)>0)
    pd_=m(D.l.values[k],D.h.values[k]);Z['sweep_day']=back(pd_);Z['below_day']=sd*(e-pd_)<0
    Wk=d.resample('W-SUN').agg(X.AG).dropna();We=Wk.index.values.astype('datetime64[ns]')+np.timedelta64(1,'D');kw=np.maximum(np.searchsorted(We,n,side='right')-1,0);Z['sweep_week']=back(m(Wk.l.values[kw],Wk.h.values[kw]))
    day=q.now.dt.normalize();asi=d[(d.index.hour<9)].groupby(lambda t:t.normalize()).agg(dict(h='max',l='min'));al=asi.l.reindex(day).values;ah=asi.h.reindex(day).values;Z['sweep_asia']=back(m(al,ah))&(q.now.dt.hour.values>=9)
    room=(sd*(m(D.h.values[k],D.l.values[k])-e))/R;Z['room_day_R']=room
    # старші ТФ: фрактали і підтримуючі FVG
    for g in(15,30,60,240):
        b=X.res(d,g);E=(b.index+pd.Timedelta(minutes=g)).values.astype('datetime64[ns]');h,l=b.h.values,b.l.values;kk=np.searchsorted(E,n,side='right')-1
        pl=np.flatnonzero((l[2:-2]<l[1:-3])&(l[2:-2]<l[:-4])&(l[2:-2]<=l[3:-1])&(l[2:-2]<=l[4:]))+2;ph=np.flatnonzero((h[2:-2]>h[1:-3])&(h[2:-2]>h[:-4])&(h[2:-2]>=h[3:-1])&(h[2:-2]>=h[4:]))+2
        F=X.fvgs(b,g);sw=np.zeros(len(q),bool);tap=np.zeros(len(q),bool);dbl=np.zeros(len(q),bool);age=np.full(len(q),np.nan)
        for i in range(len(q)):
            P=pl if sd[i]>0 else ph;V=l if sd[i]>0 else h;z=np.searchsorted(P,kk[i]-2,side='right');a=P[max(z-6,0):z];a=a[a>kk[i]-80]
            if len(a): lv=V[a];w=(sd[i]*(sl[i]-lv)<0)&(sd[i]*(e[i]-lv)>0);sw[i]=w.any();age[i]=kk[i]-a[w].min() if w.any() else np.nan;dbl[i]=(np.abs(sl[i]-lv)<.05*ad[i]).any()
            J,tp,bt,t0,t1=F[-sd[i]];y1=np.searchsorted(t0,n[i],side='right');y0=max(y1-80,0);lo,hi=sd[i]*sl[i],0
            # зона підтримки у дзеркалі: [-top .. -bot]
            w=(t1[y0:y1]>n[i])&(-tp[y0:y1]<=sd[i]*sl[i]+.0*R[i])&(-bt[y0:y1]>=sd[i]*sl[i]);tap[i]=w.any()
        nm=X.name(g);Z['fr_'+nm],Z['fvg_'+nm],Z['dbl_'+nm]=sw,tap,dbl
    # рух до дна, тренд, стиснення, стоп
    f=q.f.values;lk=np.minimum(j-1,len(C)-1);hh=pd.Series(H).rolling(int(1440/ST),min_periods=20).max().values;ll=pd.Series(L).rolling(int(1440/ST),min_periods=20).min().values;Z['leg_day']=np.where(sd>0,hh[lk]-sl,sl-ll[lk])/ad;Z['stop_atr']=R/ad
    dc=D.c.values;ma=pd.Series(dc).rolling(20,min_periods=10).mean().values;Z['trend_d20']=sd*(dc[k]-ma[k])/ad;Z['mom5d']=sd*(dc[k]-dc[np.maximum(k-5,0)])/ad
    rg=pd.Series(H-L).rolling(int(240/ST)).mean().values;rl=pd.Series(H-L).rolling(int(5*1440/ST),min_periods=200).mean().values;Z['vol4h']=(rg/rl)[lk];Z['hour']=q.now.dt.hour.values;Z['dow']=q.now.dt.dayofweek.values;Z['fresh_day_low']=(np.where(sd>0,sl<=ll[lk]+1e-12,sl>=hh[lk]-1e-12))
    for a,b in Z.items(): q[a]=b
    return q
def g5(s):
    d,co=get(s);b=pd.read_pickle('heat5.pkl');b=b[(b.s==s)&(b.cs<.5)];return feats(b,d,5,co)
def g1(s): b=pd.read_pickle('heat1.pkl');b=b[(b.s==s)&(b.cs<.5)];return feats(b,lm(s),1,0)
if __name__=='__main__':
    with Pool(2) as p: b=pd.concat(p.map(g5,list(COST)+list(N),chunksize=1),ignore_index=True);a=pd.concat(p.map(g1,['EURUSD','GBPUSD','XAUUSD'],chunksize=1),ignore_index=True)
    b.dropna(subset=['peak']).to_pickle('left5.pkl');a.dropna(subset=['peak']).to_pickle('left1.pkl');print(len(b),len(a))
