import numpy as np,pandas as pd,csv,itertools,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('his.pkl').sort_values('now').reset_index(drop=True);q['y']=(q.pk>=1)*1.;q['y3']=(q.pk>=3)*1.
# його причини «ні» → прапорці
q['r_late']=(q.late>2)&(q.base>q.f);q['r_early']=q.early>=2;q['r_opp']=q.opp>0;q['r_fail']=q.fail>=2;q['r_rows']=(q[['n1','n3','n5']].fillna(0).sum(axis=1)>=4);q['r_wall']=(q[['d5','d15','d30']].min(axis=1)<.3);q['r_range']=(q.er240<.05);q['r_high']=q.low<1;q['r_hot']=q.hot>=2
RS=[c for c in q if c.startswith('r_')];q['bad']=q[RS].sum(axis=1)
print('1) чи схожа оцінка на його відповіді');L=[]
for r in csv.DictReader(open('/home/claude/wtf/research/fractal/labels.csv')):
    s={'NAS':'NAS100'}.get(r['sym'],r['sym']);t=pd.Timestamp(r['time']);x=q[(q.k=='sec')&(q.s==s)&(q.sd==int(r['side']))&((q.now-t).abs()<=pd.Timedelta(minutes=max(20,2*int(r['tf']))))]
    if len(x): x=x.assign(k_=(x.now-t).abs()).sort_values('k_').iloc[0];L.append(dict(ans=r['answer'],**{c:float(x[c]) for c in RS+['bad','y','htf','early','late','fail','er60','er240','er1440','mv60','mv240','mv1440','conf','pos','d5','d15','d30','near','Rv','hour']}))
L=pd.DataFrame(L);print(L.groupby('ans').size().to_dict());print(L[L.ans!='maybe'].groupby('ans').mean().T.round(2).to_string())
m=q.k!='sec';cut=q[m].now.quantile(.6);tr=m&(q.now<cut);te=m&(q.now>=cut);dc=q.k=='sec'
print('\n2) кількість його причин «ні» → доходить до 1R; межа',cut)
for b in range(0,7):
    print(b,*(f"{n} n{(z&(q.bad==b)).sum()} {q.y[z&(q.bad==b)].mean():.1%}" for n,z in(('пошук',tr),('перев',te),('грудень-бот',dc)) if (z&(q.bad==b)).sum()>15))
print('по одній:');[print(f'{c:9s}',*(f"{n} є {q.y[z&q[c]].mean():.1%} (n{(z&q[c]).sum()}) нема {q.y[z&~q[c]].mean():.1%}" for n,z in(('пошук',tr),('перев',te),('груд',dc)))) for c in RS]
print('\n3) перебір поєднань 2 і 3 умов')
F=[c for c in q.columns if c not in('now','sd','e','sl','j','s','R','pk','open','k','y','y3','bad') and not c.startswith('r_')];lit={}
for c in F:
    v=q[c].astype(float);a,b=v[tr].quantile([.33,.67]);
    if v[tr].nunique()<3: lit[c+'=1']=v>0;lit[c+'=0']=v<=0
    else: lit[f'{c}<{a:.2g}']=v<=a;lit[f'{c}>{b:.2g}']=v>=b
K=list(lit);M=np.stack([lit[k].fillna(False).values for k in K]);y=q.y.values;T,E,Dd=tr.values,te.values,dc.values;base=y[T].mean(),y[E].mean();out=[];N=0
for a,b in itertools.combinations(range(len(K)),2):
    ab=M[a]&M[b]
    if (ab&T).sum()<250: continue
    for g in [None]+list(range(b+1,len(K))):
        z=ab if g is None else ab&M[g];n=(z&T).sum()
        if n<250: continue
        N+=1;out.append((y[z&T].mean(),n,a,b,g))
out=pd.DataFrame(out,columns='p n a b g'.split());out['z']=(out.p-base[0])*np.sqrt(out.n)/.5;print('перебрано поєднань',N,'база',np.round(base,3))
for nm,top in(('найкращі 200 на пошуку',out.nlargest(200,'z')),('найгірші 200',out.nsmallest(200,'z'))):
    r=[]
    for t in top.itertuples():
        z=M[t.a]&M[t.b]&(True if pd.isna(t.g) else M[int(t.g)]);r.append((y[z&E].mean(),(z&E).sum(),y[z&Dd].mean() if (z&Dd).sum()>10 else np.nan))
    r=np.array(r);print(nm,f'пошук {top.p.mean():.1%} → перевірка {np.nanmean(r[:,0]):.1%} (база {base[1]:.1%}), грудень {np.nanmean(r[:,2]):.1%} (база {y[Dd].mean():.1%}), кращі за базу {np.mean(r[:,0]>base[1]):.0%}')
    for t,x in list(zip(top.itertuples(),r))[:6]: print('   ',K[t.a],'&',K[t.b],'' if pd.isna(t.g) else '& '+K[int(t.g)],f'пошук {t.p:.1%} n{t.n} → {x[0]:.1%} n{int(x[1])}')
# контроль: той самий перебір на перемішаних результатах
rng=np.random.default_rng(0);z0=[]
for _ in range(20):
    ys=y.copy();ix=np.flatnonzero(T);ys[ix]=rng.permutation(ys[ix]);best=0
    s=out.sample(3000,random_state=int(rng.integers(1e6)))
    for t in s.itertuples(): z=M[t.a]&M[t.b]&(True if pd.isna(t.g) else M[int(t.g)])&T;best=max(best,(ys[z].mean()-base[0])*np.sqrt(z.sum())/.5)
    z0.append(best)
print('найкращий z справжній (3000 випадкових поєднань)',round(out.sample(3000,random_state=1).z.max(),2),'на перемішаних',np.round(np.mean(z0),2),'макс',np.round(max(z0),2),'| z усіх',round(out.z.max(),2))
print('\n4) модель, що сама складає поєднання')
from sklearn.ensemble import HistGradientBoostingClassifier as HG,ExtraTreesClassifier as ET
from sklearn.metrics import roc_auc_score as A
for Y in('y','y3'):
    for n,mk in(('бустинг',HG(max_iter=250,learning_rate=.03,max_leaf_nodes=12,min_samples_leaf=120,l2_regularization=5)),('ліс',ET(600,min_samples_leaf=40,max_features=.4,n_jobs=2,random_state=0))):
        x=q[F].astype(float).fillna(-9).clip(-1e6,1e6);mk.fit(x[tr],q[Y][tr]);p=pd.Series(mk.predict_proba(x)[:,1],q.index);t=p[te]>=p[te].quantile(.8);u=p[te]<=p[te].quantile(.2);g=p[dc]>=p[dc].quantile(.7)
        print(Y,n,'AUC перев',round(A(q[Y][te],p[te]),3),'грудень',round(A(q[Y][dc],p[dc]),3),f'топ20% {q[Y][te][t].mean():.1%} низ20% {q[Y][te][u].mean():.1%} усі {q[Y][te].mean():.1%} | грудень топ30% {q[Y][dc][g].mean():.1%} усі {q[Y][dc].mean():.1%}')
