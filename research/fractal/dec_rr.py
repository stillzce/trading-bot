import numpy as np,pandas as pd
from exl import get
q=pd.read_pickle('dec_str.pkl').sort_values('now');P={}
for s,z in q.groupby('s'):
    d,_=get(s);T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L=d.h.values,d.l.values
    for x in z.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));r=abs(x.e-x.sl);u=((H[j:]-x.e) if x.sd>0 else (x.e-L[j:]))/r;v=((L[j:]-x.e) if x.sd>0 else (x.e-H[j:]))/r;st=np.flatnonzero(v<=-1);n=st[0] if len(st) else len(u);P[x.Index]=(u[:n].max() if n else 0,len(st)>0)
q['pk']=[P[i][0] for i in q.index];q['stopped']=[P[i][1] for i in q.index]
m=q.hour.between(9,17)&(q.yday_dir>.4)&(q.dwt_240>0);print('узгодженість >=1R:',(q.pk>=1).sum(),(q.peak>=1).sum())
def rep(n,z):
    g=z[z.pk>=1];b=z[z.pk<1];print(f'\n{n}: {len(z)} | >=1R {len(g)} | макс {z.pk.max():.1f} {z.loc[z.pk.idxmax(),["s","f","now","sd"]].tolist()} | сума піків добрих {g.pk.sum():.0f}R, мінус погані {len(b)} => {g.pk.sum()-len(b):.0f}R, мінус спред {g.pk.sum()-len(b)-z.cs.sum():.0f}R')
    for c,t in(('r1x','1R'),('r3x','3R'),('h5','½1R+½5R'),('r10x','10R')):
        r=z[c]-z.cs;print(f'   {t}: {r.sum():+.1f}R PF {r[r>0].sum()/-r[r<0].sum():.2f} (без спреду PF {z[c][z[c]>0].sum()/-z[c][z[c]<0].sum():.2f}) плюсових {(r>0).mean():.0%} найб.мінус {r.min():.2f}')
f=lambda z:z.sort_values('now').drop_duplicates('mv')
rep('ПРАВИЛО сетапи',q[m]);rep('ПРАВИЛО рухи',f(q[m]));rep('УСІ сетапи',q);rep('УСІ рухи',f(q))
c=q[~m];g=c[c.pk>=1];print('\nпропущено сетапів >=1R:',len(g),'сума піків',round(g.pk.sum()),'макс',round(g.pk.max(),1));mv=set(q[m].mv);c2=c[~c.mv.isin(mv)];rep('пропущені рухи (правило їх не торкнулось)',f(c2))
print(g.sort_values('pk',ascending=False)[['s','f','now','sd','pk','hour','yday_dir','dwt_240','mv']].drop_duplicates('mv').head(8).round(2).to_string(index=False));print({k:int((g.pk>=k).sum()) for k in(1,2,3,5,10,20)})
