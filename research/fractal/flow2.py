import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('flow1.pkl');q['g']=np.where(q.s.isin(['BTC','ETH','SOL']),'crypto','tradfi');q=q.sort_values('t').reset_index(drop=True)
q['y1']=(q.pk>=1)*1.;q['y3']=(q.pk>=3)*1.;q['y5']=(q.pk>=5)*1.
# чесний поділ: останні 40% часу кожної групи не чіпаємо при пошуку
cut={g:x.t.quantile(.6) for g,x in q.groupby('g')};q['tr']=q.t<q.g.map(cut)
print({g:str(pd.to_datetime(c,unit='s').date()) for g,c in cut.items()},q.groupby(['g','tr']).size().to_dict())
F=[c for c in q if c not in('s','t','pk','open','g','y1','y3','y5','tr','sd')];FL=[c for c in F if c not in('f','base','R','near','dur','newlow')]
Z=q[F].copy()
for c in F: Z[c]=q.groupby('s')[c].transform(lambda x:x.rolling(400,min_periods=60).rank(pct=True))     # ранг лише за минулим
Q=pd.concat([Z.add_prefix('r_'),q],axis=1).loc[lambda d:d.r_dleg15.notna()]
n=lambda x,y:(x[y].mean()-1)*0+x[y].mean()
rows=[]
for c in F:
    v=Q['r_'+c];row=[c]
    for y in('y1','y5'):
        for tr in(True,False):
            m=(Q.tr==tr)&v.notna();hi,lo=Q[m&(v>=.8)][y],Q[m&(v<=.2)][y];hi,lo=(hi,lo) if min(len(hi),len(lo))>50 else (Q[m][y],Q[m][y])
            row+=[hi.mean()-lo.mean(),(hi.mean()-lo.mean())/np.sqrt(hi.var()/len(hi)+lo.var()/len(lo))]
    rows.append(row)
r=pd.DataFrame(rows,columns='ознака d1_tr t1_tr d1_te t1_te d5_tr t5_tr d5_te t5_te'.split()).set_index('ознака')
print(len(F),'ознак; верхні 20% мінус нижні 20%');print(r.reindex(r.t1_tr.abs().sort_values(ascending=False).index).head(14).round(3).to_string())
print('за ≥5R');print(r.reindex(r.t5_tr.abs().sort_values(ascending=False).index).head(10).round(3).to_string())
print('скільки |t|>2 на пошуку:',(r.t1_tr.abs()>2).sum(),(r.t5_tr.abs()>2).sum(),'; з них тримають знак і |t|>1.65 на перевірці:',((r.t1_tr.abs()>2)&(r.t1_te*np.sign(r.t1_tr)>1.65)).sum(),((r.t5_tr.abs()>2)&(r.t5_te*np.sign(r.t5_tr)>1.65)).sum())
try:
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from sklearn.linear_model import LogisticRegression as LR
    from sklearn.metrics import roc_auc_score as A
    def wf(cols,y,mk):
        P=pd.Series(np.nan,Q.index);e=Q.t.quantile(np.linspace(.4,1,7)).values
        for a,b in zip(e[:-1],e[1:]):
            tr=Q[Q.t<a-172800*3];te=Q[(Q.t>=a)&(Q.t<=b)];P[te.index]=mk().fit(tr[cols].fillna(.5),tr[y]).predict_proba(te[cols].fillna(.5))[:,1]
        return P
    gb=lambda:H(max_iter=150,learning_rate=.03,max_leaf_nodes=8,min_samples_leaf=150,l2_regularization=5,random_state=0);lr=lambda:LR(C=.02,max_iter=500)
    fl=['r_'+c for c in FL];pr=['r_'+c for c in F if c not in FL]+['f','base']
    for y in('y1','y3','y5'):
        for nm,cols in(('лише ціна',pr),('потік',fl),('усе',fl+pr)):
            for mn,mk in(('дерева',gb),('логіт',lr)):
                P=wf(cols,y,mk);m=P.notna();x=Q[m];p=P[m];s='';au=A(x[y],p)
                for g in('tradfi','crypto'): w=x.g==g;s+=f' {g} {A(x[y][w],p[w]):.3f}'
                t=p.groupby(x.t//(86400*30)).transform(lambda v:v.rank(pct=True));top=x[t>=.8];bot=x[t<=.2]
                print(f'{y} {nm:10s}{mn} AUC {au:.3f}{s} | топ20% {top[y].mean():.1%} усі {x[y].mean():.1%} низ20% {bot[y].mean():.1%} n {len(top)} | топ20% ≥10R {(top.pk>=10).mean():.1%} проти {(x.pk>=10).mean():.1%}')
except ImportError as e: print(e)
