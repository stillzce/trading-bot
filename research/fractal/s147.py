import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X
rd=lambda f:(lambda d:d.set_axis(X.to_ny(pd.to_datetime(d.index,unit='ms',utc=True))))(pd.read_csv(f'/home/claude/rs2/data/now_XAUUSD_{f}.csv',index_col='t'))
b=rd('10SEC_B');a=rd('10SEC_A');m=rd('1MIN_B');print(b.index[[0,-1]],m.index[[0,-1]],'спред',(a.c-b.c).dropna().median())
t=pd.Timestamp('2026-12-30 09:58');print(m['2026-12-30 09:40':'2026-12-30 10:25'].round(2).to_string())
z=X.res(m,30).tail(10);print('M30\n',z.round(2).to_string())
for M in(15,17,30,45,60):
    q=X.res(m,M);q=q[q.index+pd.Timedelta(minutes=M)<=t];h,l,c=q.h.values,q.l.values,q.c.values
    for k in range(max(2,len(q)-40),len(q)):
        if h[k]<l[k-2] and l[k-2]>3561 and not (c[k+1:]>l[k-2]).any() and h[k]<3575: print('ведмежа FVG M',M,q.index[k],round(h[k],2),round(l[k-2],2),'торкались до 09:50:',bool((m.h[(m.index>=q.index[k]+pd.Timedelta(minutes=M))&(m.index<t-pd.Timedelta(minutes=8))]>=h[k]).any()))
