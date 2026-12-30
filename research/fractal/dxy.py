import numpy as np,pandas as pd,sys,ms,pickle
W={'EURUSD':-.576,'GBPUSD':-.119,'USDCAD':.091}
def build(mode,skip=None):
    P={s:ms.load(s,mode)[0] for s in W};ix=sorted(set.intersection(*[set(d.index) for d in P.values()]));ix=np.array(ix);w={s:v for s,v in W.items() if s!=skip};tot=sum(abs(v) for v in w.values())
    c=100*np.exp(sum(v/tot*np.log(P[s].bc.reindex(ix).values/P[s].bc.reindex(ix).values[0]) for s,v in w.items()))
    o=np.r_[c[0],c[:-1]];D=pd.DataFrame({'bo':o,'bh':np.maximum(o,c),'bl':np.minimum(o,c),'bc':c},index=ix);return D
SG={'EURUSD':-1,'GBPUSD':-1,'AUDUSD':-1,'NZDUSD':-1,'USDCAD':1,'XAUUSD':-1}
T=pd.read_pickle('three.pkl');T=T[T.b.notna()&T.s.isin(SG)];pf=lambda y:y[y>0].sum()/max(-y[y<0].sum(),1e-9)
def st(q):
    y=q.b.values
    if len(y)<8: return f'n{len(y):4d}'.ljust(38)
    w=pd.Series(y).groupby((q.u//86400).values).sum();return f'n{len(y):4d} {y.mean():+.2f}R PF{pf(y):.2f} WR{(y>0).mean():.0%} t{y.sum()/np.sqrt((w**2).sum()):+.1f}'.ljust(38)
for skip in(None,'EURUSD'):
    print('\n=== DXY','з євро' if not skip else 'без євро (фунт+канадець)')
    for mode in('dec','aut'):
        D=build(mode,skip);base=15 if mode=='dec' else 60;F=ms.full(D,base);F=F[(F.blk==0)&~F.sweep&(F.f>=60)];q=T[T['mode']==mode].copy();q['need']=q.sd*q.s.map(SG)
        for win in(3600,4*3600):
            L=[]
            for r in q.itertuples():
                x=F[(F.u<=r.u)&(F.u>r.u-win)];L.append((x.sd.iloc[-1]*r.need if len(x) else 0) if len(x)==0 or x.u.is_monotonic_increasing else x.sort_values('u').sd.iloc[-1]*r.need)
            q['d']=L
            for nm,m in(('євро',q.s=='EURUSD'),('5 валют',q.s!='XAUUSD'),('золото',q.s=='XAUUSD')): print(mode,f'{win//3600}г',nm.ljust(8),'підтвердив',st(q[m&(q.d==1)]),'| проти',st(q[m&(q.d==-1)]),'| мовчав',st(q[m&(q.d==0)]))
        for m in(300,900,3600):   # WT самого DXY у зоні розвороту
            b=ms.bars(D,m);w=ms.X.wt(b);e=b.index.values+m;k=np.searchsorted(e,q.u.values,side='right')-1;h=pd.Series(w).rolling(5,min_periods=1);v=np.where(q.need>0,-h.min().values[k],h.max().values[k]);z=q.s!='XAUUSD';print(mode,f'DXY M{m//60} був у зоні розвороту за нас:',st(q[z&(v>=60)]),'| ні',st(q[z&(v<60)]))
