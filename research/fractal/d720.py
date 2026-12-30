import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import pandas as pd,numpy as np,itertools,warnings;warnings.filterwarnings('ignore')
exec(open('dec385.py').read().split("def add(x,sp)")[0])
G=[]
for r in q.itertuples():
    d=D[r.s];j=d.index.searchsorted(r.now);j2=min(j+4*1440*10,len(d));sd=r.sd
    if j2-j<200: G.append([np.nan]*12);continue
    e=d.ao.values[j] if sd>0 else d.bo.values[j];R=sd*(e-r.sl)
    H,Lw,O,C=(d[c].values[j:j2] for c in(('bh','bl','bo','bc') if sd>0 else('al','ah','ao','ac')));u,v,o_,c_=(sd*(x-e)/R for x in(H,Lw,O,C))
    z=np.flatnonzero(v<=-1);z=z[0] if len(z) else 10**9;end=min(z,len(u)-1);ls=min(-1,o_[z]) if z<10**9 else c_[-1];row=[R,max(u[:end+1].max() if z else 0,0)]
    for T in(1,2,3,5,10): y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;row.append(T if y<z else ls)
    y=np.flatnonzero(u>=1);row.append(y[0]/4 if len(y) and y[0]<z else np.nan)
    # б/у після 1R і ціль 5 / 10
    for T in(5,10):
        a=np.flatnonzero(u>=1);
        if len(a) and a[0]<z: a=a[0];b=np.flatnonzero(v[a+1:]<=0);b=a+1+b[0] if len(b) else 10**9;y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;row.append(T if y<b else 0. if b<10**9 else c_[-1])
        else: row.append(ls)
    row+=[e,z/4 if z<10**9 else np.nan];G.append(row)
q[['Rr','peak','n1R','n2','n3R','n5R','n10','t1','be5','be10','ent','tst']]=G;q=q[q.Rr>0].reset_index(drop=True)
q['spr']=q.s.map(sp)/q.R;q['day']=q.now.dt.date.astype(str)
# контекст дня і ринку
for s,g in q.groupby('s'):
    d=D[s];dd=d.resample('1D').agg({'bo':'first','bh':'max','bl':'min','bc':'last'}).dropna();i=dd.index.searchsorted(g.now.dt.normalize())
    for r,k in zip(g.itertuples(),i):
        t=d.index.searchsorted(r.now)-1;p=dd.iloc[k-1] if k else None;c=d.bc.values[t];do=dd.bo.iloc[k];dv=(dd.bh-dd.bl).iloc[max(k-5,0):k].mean() if k>1 else np.nan;x=d.iloc[max(t-5760,0):t+1]
        q.loc[r.Index,'d_open']=r.sd*(c-do)/dv if k>1 else np.nan;q.loc[r.Index,'d_prev']=r.sd*(p.bc-p.bo)/dv if k>1 else np.nan;q.loc[r.Index,'d_used']=(dd.bh.iloc[k]*0+x.bh[x.index>=dd.index[k]].max()-x.bl[x.index>=dd.index[k]].min())/dv if k>1 else np.nan
        q.loc[r.Index,'pd_sw']=float((r.sl<p.bl) if r.sd>0 else(r.sl>p.bh)) if k else np.nan;q.loc[r.Index,'stop_d']=r.R/dv if k>1 else np.nan
# скільки ринків дали сетап у той самий бік за останню годину; попередній результат на цьому ринку
q=q.sort_values('now').reset_index(drop=True);usd={'EURUSD':-1,'GBPUSD':-1,'AUDUSD':-1,'NZDUSD':-1,'USDCAD':1,'XAUUSD':-1,'NAS100':0,'US500':0,'GER40':0};q['usd']=q.s.map(usd)*q.sd
q['breadth']=[((q.now<=t)&(q.now>t-pd.Timedelta(hours=2))&(q.usd==u)&(q.usd!=0)&(q.s!=s)).sum() if u else ((q.now<=t)&(q.now>t-pd.Timedelta(hours=2))&(q.usd==0)&(q.sd==sd)&(q.s!=s)).sum() for t,u,s,sd in zip(q.now,q.usd,q.s,q.sd)]
q.to_pickle('d720.pkl');print(len(q));y=q
for c in('n1R','n2','n3R','n5R','n10','be5','be10'): print(c,round(y[c].mean(),3),'| спред≤.1',round(y[c][y.spr<=.1].mean(),3))
print('≥1R реально',(q.peak>=1).mean(),(q.peak>=1).sum())
