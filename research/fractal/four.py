import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
import t5,fractal as X
def mk(k,s): z=np.load(f'/home/claude/rs2/data/{s}_m1.npz');d=pd.DataFrame({c:z[c] for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t']*60,unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();d=d[(d.index.dayofweek<5)&(d.o>0)];return d,d.index,1e-4
t5.mkt=mk
if __name__=='__main__':
    with Pool(2) as p: r=p.map(t5.one,[('m1x',s) for s in('AUDUSD','NZDUSD','USDCAD','GER40')],chunksize=1)
    n=pd.concat([a for a,_ in r],ignore_index=True);n.to_pickle('four.pkl')
    s=open('sepdec.py').read();exec(s[:s.index("sp={};px={}")])
    sp={};px={}
    for m in('EURUSD','GBPUSD','XAUUSD','NAS100','US500','AUDUSD','NZDUSD','USDCAD','GER40'): z=np.load(f'sec/{m}_s15.npz');sp[m]=np.nanmedian(z['ac']-z['bc']);px[m]=np.nanmedian(z['bc'])
    a=pd.read_pickle('t5_new.pkl');a=a[a.s.isin(['EURUSD','GBPUSD','XAUUSD','QQQ','SPY'])&(a.k!='sec')];a=pd.concat([a,n],ignore_index=True);a=a[(a.now>='2026-08-28')&a.g1.notna()].copy()
    com={'XAUUSD':.06,'QQQ':0,'SPY':0,'GER40':0};bs=np.array([sp['NAS100']/px['NAS100']*e if s=='QQQ' else sp['US500']/px['US500']*e if s=='SPY' else sp[s] for s,e in zip(a.s,a.e)]);a['spr']=bs/a.R;a['c']=(bs+a.s.map(lambda s:com.get(s,5e-5)))/a.R
    q=dd(a);q['r']=np.logical_or.reduce([v.values for v in rules(q,['QQQ','SPY','GER40'])]);q=q[q.now>='2026-09-01'];q['m']=q.now.dt.month;q['wk']=q.now.dt.to_period('W').astype(str);q.to_pickle('nine.pkl')
    def L(x,T):
        if len(x)<5: return f'n{len(x)}'
        y=(x[f'g{T}']-x.c)[x.sort_values('now').index];eq=np.prod(1+.01*y);return f"n{len(x)} WR {(y>0).mean():.0%} PF {y[y>0].sum()/-y[y<0].sum():.2f} {y.mean():+.2f}R t{y.sum()/np.sqrt((y.groupby(x.wk).sum()**2).sum()):+.1f} ${1000*eq:,.0f}"
    N4=q.s.isin(['AUDUSD','NZDUSD','USDCAD','GER40'])
    for lab,g in(('4 НОВІ',N4),('УСІ 9',q.m>0)):
        for cap in(9,.1):
            for T in(1,5):
                print(f'\n{lab} витрати≤{cap} ціль {T}R')
                for n_,m in(('вер',q.m==9),('жов',q.m==10),('лис',q.m==11),('груд',q.m==12),('вер–лис',q.m<12),('разом',q.m>0)): b=g&m&(q.c<=cap);print('  ',n_,'правила',L(q[b&q.r],T),'| решта',L(q[b&~q.r],T))
    print({s:L(q[(q.s==s)&q.r&(q.c<=.1)&(q.m<12)],5) for s in q.s.unique()})
