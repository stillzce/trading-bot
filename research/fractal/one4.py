import numpy as np,pandas as pd,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from one3 import *
e=pd.read_pickle('exit98.pkl')[['s','f','now','sd','peak60','½ на 1R + тримати 10 дн','ціль 3R']].drop_duplicates(['s','f','now','sd'])
for c0,c in((.98,.8),(.98,.9)):
    v=q[(B['P']>B['T'][c0])&sel(P,c)];u=v[~(v.groupby(['s','sd']).now.diff()<pd.Timedelta('24h'))];n=np.where(u.r1>0,1,-1)-u.cs;h=(u.r1>0)*1.;w=h.groupby(u.w).agg(['sum','size']);rg=np.random.default_rng(1);bs=[(lambda x:x['sum'].sum()/x['size'].sum())(w.iloc[rg.integers(0,len(w),len(w))]) for _ in range(1000)]
    print(c0,c,'n',len(u),'1R',round(h.mean(),3),'95% по тижнях',np.percentile(bs,[2.5,97.5]).round(3),'тижнів',len(w),'t',round(tt(pd.Series(n,u.index),u.w),1),'довгих',round((u.sd>0).mean(),2),'стоп',round(u.stop_atr.median(),2))
    print(u.groupby('yr').r1.agg([('n','size'),('hit',lambda x:round((x>0).mean(),2))]).T.to_string());g=u.groupby('s').r1.agg([('n','size'),('hit',lambda x:round((x>0).mean(),2))]);print(g.T.to_string(),'ринків >50%',(g.hit>.5).sum(),len(g))
    m=u.merge(e,on=['s','f','now','sd'],how='left');print('пік',{k:round((m.peak60>=k).mean()*100,1) for k in(1,2,3,5,10,20)},'n',m.peak60.notna().sum(),'½+10дн',round(m['½ на 1R + тримати 10 дн'].mean(),3),'3R',round(m['ціль 3R'].mean(),3));E1=np.cumsum(n);print('ціль 1R просадка',round((np.maximum.accumulate(E1)-E1).max(),1),'серія',int(pd.Series(n<=0).astype(int).groupby((pd.Series(n)>0).cumsum()).sum().max()))
