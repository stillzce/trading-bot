import numpy as np,pandas as pd,os,warnings;warnings.filterwarnings('ignore')
from flow1 import one
from multiprocessing import Pool
def ag(x):       # ЗАМОРОЖЕНЕ правило: те саме, що у flow4
    raw=x.topacc*x.sd;day=x.t//86400;dd=raw.groupby(day).mean();a=np.array([np.nan if len(h:=dd[(dd.index<d)&(dd.index>=d-60)])<20 else (h<v).mean() for v,d in zip(raw,day)]);return np.where(x.sd>0,a,1-a)
def T(r,d): r=np.asarray(r,float);a=pd.Series(r).groupby(np.asarray(d)).agg(['sum','count']);m=r.mean();return m,m/(np.sqrt(((a['sum']-m*a['count'])**2).sum())/len(r))
if __name__=='__main__':
    SS=[s for s in 'TSLA AAPL GOOGL META AMZN MSTR PAXG XAUT EWJ IWM'.split() if os.path.exists(f'flow/{s}.npz')]
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    q['a']=np.nan
    for s,x in q.groupby('s'): q.loc[x.index,'a']=ag(x)
    q['cost']=1e-4/q.R;q['day']=q.t//86400;q.to_pickle('flow6.pkl');net=lambda x,G:np.where(x.pk>=G,G,np.where(x.open,0,-1))-x.cost.values
    def rep(n,x):
        s=f'{n:14s}'
        for k,m in(('усі',x.a.notna()),('ПРОТИ',x.a<=.3),('разом',x.a>=.7)): y=x[m];a=T(net(y,5),y.day);s+=f' | {k} n{len(y)} ≥5R {(y.pk>=5).mean():.1%} 5R {a[0]:+.3f} t{a[1]:.1f}'
        print(s)
    st=q.s.isin(['TSLA','AAPL','GOOGL','META','AMZN','MSTR','EWJ','IWM']);rep('НОВІ ринки',q[st]);rep('токени золота',q[~st])
    for s,x in q.groupby('s'): rep(s,x)
    z=q[st];rep('лонги',z[z.sd>0]);rep('шорти',z[z.sd<0]);c=pd.Timestamp('2026-08-27').timestamp();rep('до 27.08',z[z.t<c]);rep('після 27.08',z[z.t>=c])
