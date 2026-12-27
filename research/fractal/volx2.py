import numpy as np,pandas as pd,itertools,warnings;warnings.filterwarnings('ignore')
from volx import F
q=pd.read_pickle('volx.pkl');q['d']=q.now.dt.strftime('%y%m%d');NEW=['AUD_JPY','EUR_JPY','CORN_USD','WHEAT_USD','SOYBN_USD','SUGAR_USD','NATGAS_USD','DE10YB_EUR','UK10YB_GBP','USB02Y_USD','USB10Y_USD','NL25_EUR','USD_CAD'];nw=q.s.isin(NEW)
A=q.now<'2014';P=(('до14 старі',A&~nw),('до14 нові',A&nw),('14-20 старі',~A&~nw),('14-20 нові',~A&nw))
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
H=(q.r1>=1)*1.
print('база',[(n,int(m.sum()),round(H[m].mean(),3),round(q.g3[m].mean(),3)) for n,m in P])
def row(t,k):
    o=[]
    for n,m in P: y=H[m&k]-H[m].mean();g=q.g3[m&k]-q.g3[m].mean();o.append(f'{H[m&k].mean():.1%} t{tt(y,q.d[m&k]):+.1f} 3R{q.g3[m&k].mean():+.2f} t{tt(g,q.d[m&k]):+.1f} n{(m&k).sum()}' if len(y)>60 else '-')
    print(f'{t:28s}',' | '.join(o))
K={}
for c in F:
    if q[c].nunique()<=2: K[c]=q[c]>0;row(c,K[c]);continue
    e=q[c][A].quantile([.1,.2,.8,.9]).values
    for n,k in(('низ10',q[c]<=e[0]),('низ20',q[c]<=e[1]),('верх20',q[c]>=e[2]),('верх10',q[c]>=e[3])): row(f'{c} {n}',k);K[f'{c} {n}']=k
# пари: пошук на до-2014 (усі ринки), перевірка 14-20
hv=H.values;dc=pd.factorize(q.d)[0];kv={a:b.values for a,b in K.items()};Av=A.values
def st(k,m):
    i=k&m;v=hv[i]-hv[m].mean();
    if len(v)<150:return np.nan,np.nan,len(v)
    c=np.bincount(dc[i],v);return hv[i].mean(),c.sum()/np.sqrt((c**2).sum()),len(v)
R=[]
for a,b in itertools.combinations(kv,2):
    if a.rsplit(' ',1)[0]==b.rsplit(' ',1)[0]: continue
    s=st(kv[a]&kv[b],Av)
    if s[2]>=300: R.append((a+' + '+b,*s,*st(kv[a]&kv[b],~Av)))
r=pd.DataFrame(R,columns='пара h1 t1 n1 h2 t2 n2'.split()).sort_values('t1',ascending=False);print('\nпар',len(r),'кореляція t між періодами',round(r[['t1','t2']].corr().iloc[0,1],3));print(r.head(15).round(3).to_string(index=False));print('топ-30: до14 %.3f -> 14-20 %.3f (база %.3f)'%(r.head(30).h1.mean(),r.head(30).h2.mean(),hv[~Av].mean()))
from sklearn.ensemble import HistGradientBoostingClassifier as G
from sklearn.metrics import roc_auc_score as auc
def md(cols,t):
    p=np.full(len(q),np.nan)
    for Y in range(2012,2021):
        tr=(q.now<pd.Timestamp(f'{Y}-01-01')-pd.Timedelta('14D')).values;te=(q.now.dt.year==Y).values;p[te]=np.mean([G(max_iter=150,learning_rate=.03,max_leaf_nodes=10,min_samples_leaf=500,l2_regularization=30,max_features=.5,random_state=s).fit(q.loc[tr,cols],H[tr]).predict_proba(q.loc[te,cols])[:,1] for s in range(3)],0)
    k=np.isfinite(p);yr=q.now.dt.year;rk=pd.Series(p).groupby(yr.values).rank(pct=True).values;print(f'\n{t}: AUC {auc(H[k],p[k]):.4f}')
    for a in(0,.8,.9,.95,.98,.99):
        m=k&(rk>a);x=q[m];print(f'  викинути {a:.0%}: n={m.sum()} 1R {H[m].mean():.1%} (старі {H[m&~nw].mean():.1%}, нові {H[m&nw].mean():.1%}) 3R {x.g3.mean():+.3f} нетто3R {(x.g3-x.cs).mean():+.3f} нетто1R {(x.r1-x.cs).mean():+.3f}')
    return p
md(F,'модель з обсягом');md(['стоп','пролив','від_vwap_дня','від_vwap_5д','cs'],'модель без обсягу')
