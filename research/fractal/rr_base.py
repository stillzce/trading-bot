import numpy as np,pandas as pd
from exl import get
q=pd.read_pickle('dec_str.pkl').sort_values('now');P={}
for s,z in q.groupby('s'):
    d,_=get(s);T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L=d.h.values,d.l.values
    for x in z.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));r=abs(x.e-x.sl);u=((H[j:]-x.e) if x.sd>0 else (x.e-L[j:]))/r;v=((L[j:]-x.e) if x.sd>0 else (x.e-H[j:]))/r;st=np.flatnonzero(v<=-1);n=st[0] if len(st) else len(u);P[x.Index]=(u[:n].max() if n else 0,len(st)>0)
q['pk']=[P[i][0] for i in q.index];q['stopped']=[P[i][1] for i in q.index]
q[['pk']].to_pickle('dec_pk.pkl')
