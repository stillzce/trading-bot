import pandas as pd,numpy as np
b=pd.read_pickle('left5.pkl').reset_index(drop=True);a=pd.read_pickle('left1.pkl').reset_index(drop=True)
for q in(a,b): q['day']=q.s+q.now.dt.strftime('%Y%m%d')
tr=b.now<'2019'
def E(q,k='g5'):  # середній результат без витрат, похибка по днях
    g=q.groupby('day')[k].agg(['sum','size']);m=g['sum'].sum()/g['size'].sum();se=np.sqrt(((g['sum']-m*g['size'])**2).sum())/g['size'].sum();return m,m/se if se else 0
print('усі: ≥5R {:.1%} ≥10R {:.1%} ≥20R {:.1%} | вип. 16.7% 9.1% 4.8% | серед g5 {:+.3f} t{:.1f} g10 {:+.3f} t{:.1f}'.format((b.peak>=5).mean(),(b.peak>=10).mean(),(b.peak>=20).mean(),*E(b),*E(b,'g10')))
B=[c for c in b.columns if b[c].dtype==bool or c.startswith(('fr_','fvg_','dbl_','sweep','below','fresh'))]
C=dict(leg_day=[0,.3,.6,1,1.5,99],stop_atr=[0,.02,.04,.07,.12,.25,9],trend_d20=[-99,-1.5,-.5,.5,1.5,99],mom5d=[-99,-1.5,-.5,.5,1.5,99],vol4h=[0,.5,.8,1.1,1.6,99],hour=[-1,6,9,12,15,18,21,24],dow=[-1,0,1,2,3,4],f=[0,5,10,15,30,60],hi=[-99,-40,-20,0,20,99],near=[-1,.001,.3,1,3,1e9],room_day_R=[-1e9,0,2,5,10,1e9])
print('\nЧАСТКА СЕРЕД ВЕЛИКИХ (≥10R) і РЕШТИ')
big=b.peak>=10
for c in B: print(f'  {c:14s} великі {b.loc[big,c].mean():.0%} | решта {b.loc[~big,c].mean():.0%}')
R=[]
def add(n,mk,ma):
    x,y=b[mk&tr],b[mk&~tr];z=a[ma]
    if len(x)<300 or len(y)<300: return
    R.append((n,len(x),(x.peak>=10).mean(),*E(x),*E(x,'g10'),len(y),(y.peak>=10).mean(),*E(y),*E(y,'g10'),len(z),E(z)[0] if len(z)>30 else np.nan))
for c in B: v,w=b[c].astype(bool),a[c].astype(bool);add(c,v,w);add('НЕ '+c,~v,~w)
for c,e in C.items():
    for l,h in zip(e[:-1],e[1:]): add(f'{c} {l}..{h}',(b[c]>l)&(b[c]<=h),(a[c]>l)&(a[c]<=h))
for l in('sweep_day','fr_H1','fr_H4','fvg_H1','fvg_H4','sweep_week'):
    for m in('fvg_H1','fvg_H4','fr_H4','sweep_asia'):
        if l<m: add(l+' + '+m,b[l].astype(bool)&b[m].astype(bool),a[l].astype(bool)&a[m].astype(bool))
t=pd.DataFrame(R,columns='ознака n1 b10_1 e5_1 t5_1 e10_1 t10_1 n2 b10_2 e5_2 t5_2 e10_2 t10_2 nM eM'.split());pd.set_option('display.width',240);pd.set_option('display.max_rows',300)
print('\nознак',len(t));print('НАЙКРАЩІ ДО 2019 (g5) → 2019+');print(t.sort_values('t5_1',ascending=False).head(22).round(3).to_string(index=False));print('НАЙГІРШІ');print(t.sort_values('t5_1').head(10).round(3).to_string(index=False));print('кореляція е5 до/після',t.e5_1.corr(t.e5_2).round(2),' е10',t.e10_1.corr(t.e10_2).round(2))
print('\nСтабільні в обох (t5>1.5 обидва)');print(t[(t.t5_1>1.5)&(t.t5_2>1.5)].round(3).to_string(index=False))
# усі ознаки разом
from sklearn.ensemble import HistGradientBoostingRegressor as G
F=B+[c for c in C]+['himin'];x=b[F].astype(float);y=b.g5.clip(-1,5)
m=G(max_depth=4,learning_rate=.03,max_iter=250,min_samples_leaf=400,l2_regularization=5).fit(x[tr],y[tr]);p=m.predict(x[~tr]);q=b[~tr].copy();q['p']=p;q['d']=pd.qcut(q.p.rank(method='first'),[0,.1,.25,.5,.75,.9,.97,1],labels=False)
print('\nРАЗОМ: навчання до 2019 → 2019+');
for i,g in q.groupby('d'): print(f"  група {i} n={len(g)} ≥5R {(g.peak>=5).mean():.1%} ≥10R {(g.peak>=10).mean():.1%} | 5R без витрат {E(g)[0]:+.3f} (t {E(g)[1]:.1f}) після {(g.g5-g.cs).mean():+.3f} | 10R {E(g,'g10')[0]:+.3f} (t {E(g,'g10')[1]:.1f}) після {(g.g10-g.cs).mean():+.3f}")
pa=m.predict(a[F].astype(float));a['p']=pa;th=np.quantile(p,.9);z=a[a.p>=th];print('2026 M1 верхні 10%:',len(z),E(z),'решта',E(a[a.p<th]))
from sklearn.inspection import permutation_importance as PI
s=np.random.default_rng(0).choice(np.flatnonzero(~tr.values),30000,replace=False);im=PI(m,x.iloc[s],y.iloc[s],n_repeats=5,random_state=0);print('важливість',sorted(zip(im.importances_mean.round(5),F),reverse=True)[:8])
q.to_pickle('left_q.pkl')
