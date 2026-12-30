import lzma,pickle,numpy as np,pandas as pd,lad as LD
from allsec import TF
Q=LD.Q;ts=lambda a:pd.to_datetime(a,unit='s')
D=[]
for tg in('','_x'):
    o=pickle.loads(lzma.decompress(open(f'/home/claude/rs2/data/US500_s1{tg}.xz','rb').read()));t=np.cumsum(o['t']);bc=np.cumsum(o['bc'].astype('int64'));d=pd.DataFrame({c:(bc if c=='bc' else bc+o[c])*1e-3 for c in('bo','bh','bl','bc','ao','ah','al','ac')},index=t);print(tg,ts(t[0]),ts(t[-1]),len(d));D.append(d)
D=pd.concat(D);D=D[~D.index.duplicated()].sort_index();T=D.index.values;g=np.flatnonzero(np.diff(T)>1800);print('дірки',[(str(ts(T[i])),str(ts(T[i+1]))) for i in g if T[i]>1766000000][-8:])
x=Q[(Q.s=='US500')&(Q.sd==1)&(pd.to_datetime(Q.now)>='2026-12-18 04:40')&(pd.to_datetime(Q.now)<='2026-12-18 04:50')];print(x[['now','ent','sl','peak','spr']]);x=x.iloc[0]
tn=int((pd.Timestamp(x.now)-pd.Timedelta(hours=7)).tz_localize('America/New_York').timestamp())
LD.SEC=TF+[600,900,1800,3600];S=LD.opp(D,1);t=D.index.values;j=np.searchsorted(t,tn);e=D.ao.values[j];R=e-x.sl;h,l,c=((D[k].values[j:]-e)/R for k in('bh','bl','bc'));tt=t[j:];pk=np.maximum.accumulate(h)
z=np.flatnonzero(l<=-1);st=z[0] if len(z) else 10**9;print('вхід',e,'R',R,'стоп',z[:1],'пік',pk[-1],'через год',(tt[h.argmax()]-tn)/3600,'дані до',ts(tt[-1]))
for a in(1,2,3,5,10,20,30):
    k=np.searchsorted(pk,a)
    if k<len(tt): print(f'  {a}R через {(tt[k]-tn)/60:.0f} хв; найглибший відкат перед цим після 1R {l[np.searchsorted(pk,1):k].min() if k>np.searchsorted(pk,1) else 0:+.2f}')
for m in LD.SEC:
    v=S[m,1][0];k=np.searchsorted(tt,v[(v>tn)&(v<=tt[-1])]);k=k[(k<len(tt))&(k<st)];k=k[pk[k]>=1]
    print(f'S{m}',' '.join(f'{(tt[i]-tn)/60:.0f}хв/{pk[i]:.1f}→{c[i]:+.1f}' for i in k[:5]),'| усього',len(k))
