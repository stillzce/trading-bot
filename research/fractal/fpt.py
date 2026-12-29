import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
r=pd.read_pickle('fp.pkl');r=r.sort_values('now').reset_index(drop=True);F=list(r.columns[1:r.columns.get_loc('s')]);cr=r.s.isin(['BTC','ETH','SOL']);r['cs']=np.where(cr,6e-4,1e-4)*r.e/r.R
r['y1']=(r.pk>=1)*1.;r['g5']=np.where(r.pk>=5,5,np.where(r.open,0,-1));r['g3']=np.where(r.pk>=3,3,np.where(r.open,0,-1))
cut=pd.Timestamp('2026-09-01');A,B=r.now<cut,r.now>=cut;print('сетапів',len(r),'пошук до вересня',A.sum(),'перевірка вересень–грудень',B.sum(),'| до 1R',r.y1.mean().round(3),'| медіана ознак із пропуском',r[F].isna().mean().max().round(3))
rk=r.groupby('s')[F].rank(pct=True);wk=r.now.dt.to_period('W').astype(str)
def T(m,g,c):  # різниця проти решти, кластер тиждень
    a,b=r[c][m&g],r[c][~m&g];z=pd.concat([(a-a.mean())/len(a),-(b-b.mean())/len(b)]);z=z.groupby(wk[z.index]).sum();return a.mean()-b.mean(),(a.mean()-b.mean())/np.sqrt((z**2).sum())
ALL=pd.Series(True,r.index);rows=[]
for f in F:
    for n,m in(('низ30%',rk[f]<=.3),('верх30%',rk[f]>=.7)):
        d,t=T(m,ALL,'y1');rows.append((abs(t),f"{f:42s}{n:8s} n{m.sum():5d} до1R {r.y1[m].mean():.1%} t{t:+.1f} | пошук {T(m,A,'y1')[0]*100:+.1f} перевірка {T(m,B,'y1')[0]*100:+.1f} | крипта {T(m,cr,'y1')[0]*100:+.1f} решта {T(m,~cr,'y1')[0]*100:+.1f} | M1–3 {T(m,r.f<=3,'y1')[0]*100:+.1f} M5+ {T(m,r.f>=5,'y1')[0]*100:+.1f} | 5R {T(m,ALL,'g5')[0]:+.2f} t{T(m,ALL,'g5')[1]:+.1f}"))
for _,x in sorted(rows,reverse=True): print(x)
# поєднання 2 і 3 ознак: шукаємо до вересня, дивимось далі; контроль на перемішаних результатах
import itertools
M={};
for f in F:
    for n,m in(('↓',rk[f]<=.33),('↑',rk[f]>=.67)): M[f+n]=m.values
K=list(M);X=np.array([M[k] for k in K]);a,b=A.values,B.values;y=r.y1.values
def scan(y):
    o=[]
    for i,j in itertools.combinations(range(len(K)),2):
        z=X[i]&X[j];na=(z&a).sum()
        if na<250: continue
        o.append((y[z&a].mean()-1.96*0*1,i,j,-1,na,(z&b).sum(),y[z&b].mean()))
        for k in range(j+1,len(K)):
            q=z&X[k];na=(q&a).sum()
            if na>=250: o.append((y[q&a].mean(),i,j,k,na,(q&b).sum(),y[q&b].mean()))
    return pd.DataFrame(o,columns='p i j k na nb pb'.split())
o=scan(y);o['z']=(o.p-y[a].mean())*np.sqrt(o.na);o=o.sort_values('z',ascending=False);print('\nпоєднань',len(o),'база пошук/перевірка',y[a].mean().round(3),y[b].mean().round(3));
for n in(20,100,500): h=o.head(n);print(f'топ {n}: пошук {h.p.mean():.1%} → перевірка {h.pb.mean():.1%}; гірші {n}: {o.tail(n).p.mean():.1%} → {o.tail(n).pb.mean():.1%}')
for x in o.head(8).itertuples(): print('  ',' + '.join(K[c] for c in(x.i,x.j,x.k) if c>=0),f'{x.p:.1%} n{x.na} → {x.pb:.1%} n{x.nb}')
ys=np.random.default_rng(0).permutation(y);w=scan(ys);w['z']=(w.p-ys[a].mean())*np.sqrt(w.na);print('пустушка (перемішані результати): найкращий',w.z.max().round(2),'проти справжнього',o.z.max().round(2))
from sklearn.ensemble import HistGradientBoostingClassifier as HG
from sklearn.metrics import roc_auc_score as AU
x=rk.assign(f=np.log(r.f),b=np.log(r.base))
for c,yy in(('1R',r.pk>=1),('3R',r.pk>=3),('5R',r.pk>=5)):
    p=HG(max_iter=150,learning_rate=.03,max_leaf_nodes=8,min_samples_leaf=150,l2_regularization=10).fit(x[a],yy[a]).predict_proba(x[b])[:,1];top=p>=np.quantile(p,.8);v=r[b][top];v2=v[v.cs<=.1];print(f'модель {c}: AUC {AU(yy[b],p):.3f} | топ20% {yy[b][top].mean():.1%} проти {yy[b].mean():.1%} | спред≤0.1 n{len(v2)} чисто 3R {(v2.g3-v2.cs).mean():+.3f} 5R {(v2.g5-v2.cs).mean():+.3f} (усі: {(lambda u:(u.g5-u.cs).mean())(r[b][r[b].cs<=.1]):+.3f})')
