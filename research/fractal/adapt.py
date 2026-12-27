# research only: адаптивний відбір входів. Кожне рішення лише з уже закритих сетапів.
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
from sklearn.linear_model import LogisticRegression as LR
from sklearn.ensemble import HistGradientBoostingClassifier as G
A=pd.read_pickle('nctx.pkl');A=A[A.bars_from_low.notna()].sort_values('now').reset_index(drop=True);N=pd.read_pickle('one1X.pkl');A=pd.concat([A,N[['wt_60','wt_240','wt_1440','dwt_60','dwt_240','dwt_1440','e100_60','e100_240','e100_1440','eff_240','eff_1440','rsi_240']]],axis=1);A=A[A.now>='2024-01-01'].reset_index(drop=True)
Y=pd.read_pickle('year.pkl')[['s','f','now','sd','pk','out','t1','t3','t10','up','dead']].drop_duplicates(['s','f','now','sd']);A=A.merge(Y,on=['s','f','now','sd'],how='left')
def res(s):   # коли став відомий результат 1R
    d,_=get(s);d=d[d.index>='2023-12-20'];T=d.index.values.astype('datetime64[ns]')+np.timedelta64(5,'m');H,L=d.h.values,d.l.values;z=A[A.s==s];o=[]
    for x in z.itertuples():
        j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));b=min(j+6000,len(T));r=abs(x.e-x.sl);u=((H[j:b]>=x.e+r) if x.sd>0 else(L[j:b]<=x.e-r));v=((L[j:b]<=x.sl) if x.sd>0 else(H[j:b]>=x.sl));w=np.flatnonzero(u|v);o.append((T[j+w[0]] if len(w) else np.datetime64('2030-01-01'),float(u[w[0]] and not v[w[0]]) if len(w) else 0.))
    return pd.DataFrame(o,index=z.index,columns=['known','win'])
IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD']
num='yday_dir trend_d20 mom5d eff_240 eff_1440 e100_60 e100_240 e100_1440 wt_60 wt_240 wt_1440 dwt_60 dwt_240 dwt_1440 day_used pos_week pos_today vol4h leg_day stop_atr try_n failed_n disp yday_rng near peer_1h peer_24h cs bars_from_low vs_dayopen'.split();bo='sweep_day sweep_asia both_low fr_H4x fvg_H4x fr_Dx fvg_Dx inFVGagainst_H4'.split()
if __name__=='__main__':
    with Pool(2) as p: A=A.join(pd.concat(p.map(res,list(A.s.unique()),chunksize=1)))
    F=A[num].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan);base=A.now<'2026-09-01'
    Z=np.zeros((len(A),len(num)))
    for i,c in enumerate(num): r=np.sort(F[c][base].dropna().values);v=np.searchsorted(r,F[c].values)/len(r)-.5;Z[:,i]=np.where(F[c].isna(),0,v)*2      # лише шкала, без результатів
    E=[A[c].fillna(False).astype(bool).values*.8-.4 for c in bo]+[A.s.isin(g).values*1. for g in(IX,['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY'],['XAU','XAGUSD','COPPERCMDUSD'],['OIL','BRENTCMDUSD'],['BTCUSD','ETHUSD'])]+[(A.sd>0).values*.8-.4]+[A.hour.between(a,b-1).values*.8 for a,b in((0,9),(9,12),(12,15),(15,18),(18,24))]
    X=np.column_stack([Z]+E).astype(np.float32);y=A.win.values;known=A.known.values.astype('datetime64[ns]');now=A.now.values.astype('datetime64[ns]');day=A.now.dt.normalize().values
    # клітинки контексту: вчора × фаза дня × H4 × тиждень
    b3=lambda v,a,b:np.where(v<a,0,np.where(v>b,2,1));cy=b3(F.yday_dir.fillna(0).values,-.4,.4);cd=b3(F.day_used.fillna(.5).values,.4,.8);ch=(F.dwt_240.fillna(0).values>0)*1;cw=b3(F.pos_week.fillna(.5).values,.3,.7);cr=(A.try_n.values>0)*1;cell=cy*36+cd*12+ch*6+cw*2+cr
    days=[d for d in np.unique(day) if d>=np.datetime64('2026-09-15')];S={}
    def put(k,i,v): S.setdefault(k,np.full(len(A),np.nan))[i]=v
    for mem,st in(('з вер','2026-09-01'),('з 2024','2024-01-01')):
        s0=np.datetime64(st);gb=None
        for n_,d in enumerate(days):
            i=np.flatnonzero(day==d);tr=np.flatnonzero((known<d)&(now>=s0))
            if len(tr)<150: continue
            age=(d-now[tr])/np.timedelta64(1,'D');w=.5**(age/(30 if st>'2026' else 180));yt=y[tr];m0=np.average(yt,weights=w)
            D=((X[i][:,None,:]-X[tr][None])**2).sum(2) if len(tr)<8000 else np.stack([((X[a]-X[tr])**2).sum(1) for a in i])
            K=60 if len(tr)<8000 else 200;K=min(K,len(tr)//3);nn=np.argpartition(D,K,axis=1)[:,:K];put('схожі '+mem,i,np.array([(w[a]*yt[a]).sum()/w[a].sum() for a in nn]))
            put('ваги '+mem,i,LR(C=.02 if len(tr)<8000 else .01,max_iter=300).fit(X[tr],yt,sample_weight=w).predict_proba(X[i])[:,1])
            nw=np.bincount(cell[tr],w,108);gw=np.bincount(cell[tr],w*yt,108);put('клітинки '+mem,i,((gw+15*m0)/(nw+15))[cell[i]])
            if gb is None or n_%5==0: gb=G(max_iter=60,learning_rate=.05,max_leaf_nodes=6,min_samples_leaf=40 if len(tr)<8000 else 300,l2_regularization=20,random_state=0).fit(X[tr],yt,sample_weight=w)
            put('дерева '+mem,i,gb.predict_proba(X[i])[:,1])
    P=pd.DataFrame(S)
    for mem in('з вер','з 2024'): c=[k for k in P if k.endswith(mem)];P['разом '+mem]=P[c].rank(pct=True).mean(axis=1)
    A=pd.concat([A,P.add_prefix('p_')],axis=1);A.to_pickle('adapt.pkl')
