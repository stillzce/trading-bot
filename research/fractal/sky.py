# чи можна в момент 1R впізнати угоду, що піде на 5R+ (навчання лише на минулому)
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
from sklearn.ensemble import HistGradientBoostingClassifier as G
from sklearn.metrics import roc_auc_score as auc
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()&(q.peak>=1)&(q.now>='2012')].sort_values('now').reset_index(drop=True);SS=list(q.s.unique());m5=np.timedelta64(5,'m')
def one(s):
    d,_=get(s);T=d.index.values.astype('datetime64[ns]')+m5;H,L,C,O=d.h.values,d.l.values,d.c.values,d.o.values;z=q[q.s==s];o=[]
    for x in z.itertuples():
        sd=x.sd;e=sd*x.e;r=e-sd*x.sl;j=int(np.searchsorted(T,np.datetime64(x.now),side='right'));b=min(j+4000,len(C));u=((H if sd>0 else -L)[j:b]-e)/r;v=((L if sd>0 else -H)[j:b]-e)/r;w=np.flatnonzero(u>=1)
        if not len(w): o.append([np.nan]*7);continue
        i=w[0];st=np.flatnonzero(v<=-1);S=st[0] if len(st) else len(v);
        if S<=i: o.append([np.nan]*7);continue
        # далі від кінця свічки 1R: стоп у БУ чи старий
        z2=v[i+1:];u2=u[i+1:];k=np.flatnonzero(z2<=-1);k=k[0] if len(k) else len(z2);p=u2[:k].max() if k else 1
        k0=np.flatnonzero(z2<=0);k0=k0[0] if len(k0) else len(z2);p0=u2[:k0].max() if k0 else 1
        o.append([v[:i+1].min(),np.log((i+1)*5/x.f),(sd*C[j+i]-e)/r,np.abs(np.diff(C[max(j+i-12,0):j+i+1])).sum()/r,float(pd.Timestamp(T[j+i]).hour),p,p0])
    return pd.DataFrame(o,index=z.index,columns='dip lb cl1 path hr1 pk pk0'.split())
if __name__=='__main__':
    with Pool(2) as p: q=q.join(pd.concat(p.map(one,SS,chunksize=1)))
    q=q[q.pk.notna()].reset_index(drop=True);y=(q.pk>=5)*1;yr=q.now.dt.year
    X=q.drop(columns=['s','e','sl','r1','r3','r5','peak','g3','g5','g10','now','pk','pk0']).apply(pd.to_numeric,errors='coerce').astype('float32').replace([np.inf,-np.inf],np.nan);P=pd.Series(np.nan,q.index)
    for Y in range(2016,2027):
        tr=q.now<pd.Timestamp(f'{Y}-01-01')-pd.Timedelta('30D');P[yr==Y]=G(max_iter=150,learning_rate=.03,max_leaf_nodes=10,min_samples_leaf=500,l2_regularization=30,random_state=1).fit(X[tr],y[tr]).predict_proba(X[yr==Y])[:,1]
    pd.to_pickle(q.assign(P=P),'sky.pkl')
    k=P.notna();print('дійшли до 1R:',k.sum(),'AUC вгадування >=5R:',round(auc(y[k],P[k]),3),'з 2023:',round(auc(y[k&(yr>=2023)],P[k&(yr>=2023)]),3));R=P.groupby(yr).rank(pct=True)
    for a,b in((0,.1),(.1,.5),(.5,.9),(.9,.95),(.95,1)):
        m=k&(R>a)&(R<=b);n=m&(yr>=2023);ev=lambda t,mm:(np.where(q.pk[mm]>=t,t,-1)).mean();print(f'{a}-{b}: n={m.sum()} ≥3R {(q.pk[m]>=3).mean():.1%} ≥5R {y[m].mean():.1%} ≥10R {(q.pk[m]>=10).mean():.1%} | з БУ ≥5R {(q.pk0[m]>=5).mean():.1%} | 23-26 ≥5R {y[n].mean():.1%}; тримати до 5R {(6*y[m].mean()-1):+.2f}R проти взяти 1R')
