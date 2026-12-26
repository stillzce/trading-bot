import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].copy()
q['hit']=(q.r1>0)*1.;q['n3']=q.g3-q.cs;q['day']=q.s+q.now.dt.strftime('%y%m%d')
A,B,C=q.now<'2019',(q.now>='2019')&(q.now<'2023'),q.now>='2023';PR=(('до19',A),('19-22',B),('23-26',C))
print('база: 1R',[round(q[m].hit.mean()*100,1) for _,m in PR],'брутто 3R',[round(q[m].g3.mean(),3) for _,m in PR],'n',[m.sum() for _,m in PR])
bs={n:(q[m].hit.mean(),q[m].g3.mean()) for n,m in PR}
def row(t,k):
    o=[];
    for n,m in PR:
        y=q[m&k]; 
        if len(y)<50:o.append('   —   ');continue
        g=y.g3-bs[n][1];cl=g.groupby(y.day).sum();tt=cl.sum()/np.sqrt((cl**2).sum());o.append(f'{y.hit.mean()*100:5.1f}% {y.g3.mean():+.3f} t{tt:+.1f} ({len(y)})')
    print(f'{t:34s}',' | '.join(o))
F=[c for c in 'disp body closepos bars_from_low peer_since_low peer_1h peer_24h vs_dayopen day_used pos_today pos_week vs_weekopen squeeze stop_vs_leg fall_speed yday_dir yday_rng round h4_mom'.split()]
for c in F:
    e=q[A][c].quantile([.2,.8]).values;row(c+' низ20%',q[c]<=e[0]);row(c+' верх20%',q[c]>=e[1])
for c in('smt','smt_rev','both_low','own_new_low'): row(c,q[c].fillna(False).astype(bool))
for v in(1,0,-1): row(f'денний контекст {v}',q.ctx==v)
for v in(0,1,2): row(f'спроба {v+1}',q.try_n==v)
row('спроба 4+',q.try_n>=3);row('були вибиті 1+',q.failed_n>0);row('були вибиті 3+',q.failed_n>2);row('протилежний сигнал був',q.opp_n>0);row('inside вчора',q.inside_yday.fillna(False).astype(bool))
row('SMT+вчора знято',q.smt.fillna(False).astype(bool)&q.sweep_day);row('SMT+контекст',q.smt.fillna(False).astype(bool)&(q.ctx==1));row('контекст+вчора знято',(q.ctx==1)&q.sweep_day)
# машина з усіма ознаками разом, навчання лише на минулому
from sklearn.ensemble import HistGradientBoostingClassifier as G
X=q.select_dtypes(['number','bool','object']).drop(columns=[c for c in 's e sl r1 r3 r5 peak g3 g5 g10 hit n3 day'.split() if c in q]);X=X.apply(pd.to_numeric,errors='coerce').astype(float);print('ознак',X.shape[1])
P=pd.Series(np.nan,q.index);P3=P.copy()
for y in range(2016,2027):
    tr=(q.now<f'{y}-01-01')&(q.now>=f'2008');tr&=q.now<pd.Timestamp(f'{y}-01-01')-pd.Timedelta('14D');te=q.now.dt.year==y
    kw=dict(max_iter=150,learning_rate=.03,max_leaf_nodes=12,min_samples_leaf=400,l2_regularization=20,random_state=1)
    P[te]=G(**kw).fit(X[tr],q.hit[tr]).predict_proba(X[te])[:,1];P3[te]=G(**kw).fit(X[tr],q.g3[tr]>=2.99).predict_proba(X[te])[:,1]
from sklearn.metrics import roc_auc_score as auc
z=q[P.notna()].copy();z['p']=P;z['p3']=P3;z['yr']=z.now.dt.year
for nm,p,t in(('1R','p',z.hit),('3R','p3',(z.g3>=2.99)*1)):
    r=z.groupby('yr')[p].rank(pct=True);print(nm,'AUC',round(auc(t,z[p]),4))
    for a,b in((0,.1),(.1,.5),(.5,.9),(.9,.95),(.95,1.01)):
        k=z[(r>a)&(r<=b)];print(f'  {a}-{b}: n={len(k)} 1R {k.hit.mean():.1%} 3R {(k.g3>=2.99).mean():.1%} брутто {k.g3.mean():+.3f} нетто {k.n3.mean():+.3f} ≥10R {(k.peak>=10).mean():.1%} | 23-26: 1R {k[k.yr>=2023].hit.mean():.1%} брутто {k[k.yr>=2023].g3.mean():+.3f} нетто {k[k.yr>=2023].n3.mean():+.3f}')
z.to_pickle('nml.pkl')
