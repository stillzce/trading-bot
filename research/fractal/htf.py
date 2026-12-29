import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,ctypes as C,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
L=C.CDLL('/home/claude/w/z.so');I=lambda a:np.ascontiguousarray(a,dtype=np.int64).ctypes.data_as(C.c_void_p);D=lambda a:np.ascontiguousarray(a,dtype=np.float64).ctypes.data_as(C.c_void_p)
q0=pd.read_pickle('nctx.pkl')[['s','f','now','sd','e','sl','r1','r3','r5','cs','peak']]
def one(s):
    q=q0[q0.s==s].sort_values(['now','f'],ascending=[True,False]).reset_index(drop=True);keep=[];La={1:[],-1:[]}
    for t,sd,e,sl in zip(q.now.values,q.sd,q.e,q.sl):
        a=La[sd];ok=not any(t-tt<np.timedelta64(48,'h') and abs(x-sl)<.25*abs(e-sl) for x,tt in a[-40:]);keep.append(ok)
        if ok:a.append((sl,t))
    q=q[keep].reset_index(drop=True);d,_=get(s);d=d[~d.index.duplicated()].sort_index();n=len(d);te=(d.index+pd.Timedelta(minutes=5)).values
    for m in(15,30,60,240):
        b=X.res(d,m);en=(b.index+pd.Timedelta(minutes=m)).values
        for sd in(1,-1):
            h,l,c=(b.h.values,b.l.values,b.c.values) if sd>0 else (-b.l.values,-b.h.values,-b.c.values);h5=np.ascontiguousarray(d.h.values if sd>0 else -d.l.values,dtype=float)
            j=np.flatnonzero(h[2:]<l[:-2])+2;lo,hi=h[j],l[j-2]
            # закриття тілом вище дальнього краю на своєму ТФ
            cl=np.full(len(j),len(b));st=[]                      # наступний бар із c>hi
            for x,k in enumerate(j):
                w=c[k+1:k+400];y=np.flatnonzero(w>hi[x]);cl[x]=k+1+y[0] if len(y) else min(k+400,len(b))
            B=np.searchsorted(te,en[j],side='left')+1;E=np.where(cl<len(b),np.searchsorted(te,en[np.minimum(cl,len(b)-1)],side='left')+1,n+1)
            t1,t2,t3=(np.zeros(len(j),np.int64) for _ in range(3));lo,hi=np.ascontiguousarray(lo),np.ascontiguousarray(hi);B,E=B.astype(np.int64),E.astype(np.int64)
            L.ev(C.c_long(len(j)),C.c_long(n),I(B),I(E),D(lo),D(hi),D(h5),t1.ctypes.data_as(C.c_void_p),t2.ctypes.data_as(C.c_void_p),t3.ctypes.data_as(C.c_void_p))
            ix=q.index[q.sd==sd];t=np.searchsorted(te,q.now.values[ix],side='right').astype(np.int64);p=(sd*q.e.values[ix]).astype(float);R=(q.e-q.sl).abs().values[ix]
            for mode in range(4):
                a,f,u=(np.zeros(len(ix)) for _ in range(3));L.near(C.c_long(len(ix)),C.c_long(len(j)),I(t),D(p),I(B),I(E),D(lo),D(hi),I(t1),I(t2),I(t3),C.c_int(mode),C.c_long(min(400*m//5,20000)),*(v.ctypes.data_as(C.c_void_p) for v in(a,f,u)))
                q.loc[ix,f'n{m}_{mode}']=a/R;q.loc[ix,f'x{m}_{mode}']=f/R;q.loc[ix,f'u{m}_{mode}']=u
    print(s,len(q),flush=True);return q
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,sorted(q0.s.unique()),chunksize=1),ignore_index=True)
    q.to_pickle('htf.pkl');print(q.shape)
