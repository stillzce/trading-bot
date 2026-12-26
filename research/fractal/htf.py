import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X
from exl import get
from multiprocessing import Pool
b0=pd.read_pickle('left5.pkl').reset_index(drop=True)
def one(s):
    d,_=get(s);q=b0[b0.s==s].copy();n=q.now.values.astype('datetime64[ns]');sd=q.sd.values;e=q.e.values;sl=q.sl.values
    D=d.resample('1D').agg(X.AG).dropna();P={'H4':X.res(d,240),'D':D,'W':D.resample('W-SUN').agg(X.AG).dropna(),'M':D.resample('MS').agg(X.AG).dropna(),'Q':D.resample('QS').agg(X.AG).dropna()}
    end={'H4':lambda i:i+pd.Timedelta('4h'),'D':lambda i:i+pd.Timedelta('1D'),'W':lambda i:i+pd.Timedelta('1D'),'M':lambda i:i+pd.offsets.MonthBegin(1),'Q':lambda i:i+pd.offsets.QuarterBegin(1,startingMonth=1)}
    De=(D.index+pd.Timedelta('1D')).values.astype('datetime64[ns]');kd=np.searchsorted(De,n,side='right')-1;dl,dh=D.l.values,D.h.values
    for g,B in P.items():
        E=pd.DatetimeIndex([end[g](i) for i in B.index]).values.astype('datetime64[ns]');k=np.searchsorted(E,n,side='right')-1;h,l,c=B.h.values,B.l.values,B.c.values;N=len(q)
        pr=np.zeros(N,bool);fr=np.zeros(N,bool);fu=np.zeros(N,bool);fv=np.zeros(N,bool);fv1=np.zeros(N,bool);ag=np.zeros(N,bool);inr=np.full(N,np.nan)
        pl=np.flatnonzero((l[1:-1]<l[:-2])&(l[1:-1]<=l[2:]))+1;ph=np.flatnonzero((h[1:-1]>h[:-2])&(h[1:-1]>=h[2:]))+1
        J=np.arange(2,len(B));bull=J[l[2:]>h[:-2]];bear=J[h[2:]<l[:-2]];st=np.searchsorted(De,E,side='right')  # перший день після закриття свічки
        for i in range(N):
            K=k[i]
            if K<3: continue
            u=sd[i]>0;V=l if u else h;S=1 if u else -1
            if g!='H4': lv=V[K];pr[i]=(S*(sl[i]-lv)<0)&(S*(e[i]-lv)>0)
            a=(pl if u else ph);a=a[max(np.searchsorted(a,K-1,side='right')-8,0):np.searchsorted(a,K-1,side='right')]
            for p in a:
                lv=V[p]
                if S*(sl[i]-lv)<0<S*(e[i]-lv):
                    fr[i]=True
                    if g!='H4':
                        w=(dl if u else dh)[st[p+1]:kd[i]+1] if st[p+1]<=kd[i] else []   # чи торкались після формування і до сьогодні
                        if len(w)==0 or (w.min()>lv if u else w.max()<lv): fu[i]=True
            for own,arr in((True,bull if u else bear),(False,bear if u else bull)):
                z=np.searchsorted(arr,K,side='right');
                for p in arr[max(z-12,0):z]:
                    if u==own: lo,hi=h[p-2],l[p]      # бичача прогалина
                    else: lo,hi=h[p],l[p-2]
                    if own:
                        cl=c[p+1:K+1];alive=not((cl<lo).any() if u else (cl>hi).any())
                        if alive and lo<=sl[i]<=hi:
                            fv[i]=True;mid=(l if u else h)[p+1:K+1]
                            if len(mid)==0 or ((mid.min()>hi) if u else (mid.max()<lo)): fv1[i]=True
                    else:
                        cl=c[p+1:K+1];alive=not((cl>hi).any() if u else (cl<lo).any())
                        if alive and lo<=e[i]<=hi: ag[i]=True
            rng=h[max(K-19,0):K+1].max()-l[max(K-19,0):K+1].min();inr[i]=(sl[i]-l[max(K-19,0):K+1].min())/rng if u else (h[max(K-19,0):K+1].max()-sl[i])/rng
        if g!='H4': q['prev_'+g]=pr;q['frU_'+g]=fu
        q['fr_'+g+'x']=fr;q['fvg_'+g+'x']=fv;q['fvg1_'+g+'x']=fv1;q['inFVGagainst_'+g]=ag;q['pos_'+g]=inr
    return q
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,list(b0.s.unique()),chunksize=1),ignore_index=True)
    q.to_pickle('htf.pkl')
