import numpy as np,pandas as pd,warnings,sys;warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier as G
from multiprocessing import Pool
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True);N=pd.read_pickle('one1X.pkl');q['yr']=q.now.dt.year
Z=q.drop(columns=['s','e','sl','r1','r3','r5','peak','g3','g5','g10','now','yr']).apply(pd.to_numeric,errors='coerce').astype('float32').replace([np.inf,-np.inf],np.nan);old=Z.shape[1];Zv=np.hstack([Z.values,N.replace([np.inf,-np.inf],np.nan).values]).astype(np.float32);y0=((q.r1>0)&(q.cs<.9)).values*1;now=q.now.values;YR=q.yr.values
def run(a):
    seed,mode=a;y=y0.copy();rng=np.random.default_rng(seed)
    if mode=='placebo':
        for yy in np.unique(YR): i=np.flatnonzero(YR==yy);y[i]=y[rng.permutation(i)]
    XX=Zv[:,:old] if mode=='old' else Zv;P=np.full(len(q),np.nan)
    for Y in range(2015,2027):
        tr=np.flatnonzero(now<np.datetime64(f'{Y}-01-01')-np.timedelta64(14,'D'));te=np.flatnonzero(YR==Y);gc=np.flatnonzero(np.isfinite(XX[tr]).sum(0)>5000);P[te]=G(max_iter=150,learning_rate=.03,max_leaf_nodes=10,min_samples_leaf=600,l2_regularization=30,max_features=.3,random_state=seed).fit(XX[tr][:,gc],y[tr]).predict_proba(XX[te][:,gc])[:,1]
    return a,P,y
if __name__=='__main__':
    J=[(s,'new') for s in range(4)]+[(s,'old') for s in range(3)]+[(s,'placebo') for s in range(5)];R=[]
    with Pool(2) as p:
        for r in p.imap(run,J): R.append(r);pd.to_pickle(R,'one2.pkl');print('ready',r[0],flush=True)
