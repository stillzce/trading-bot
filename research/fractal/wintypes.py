import pandas as pd,numpy as np,warnings;warnings.filterwarnings('ignore')
exec(open('dec385.py').read().split("F=[c for c in q.columns")[0])
F=['wt5','wt15','wt30','wt60','wt120','wt240','late','opp','fail','n1','d1','n3','d3','n5','d5','n15','d15','n30','d30','Rv','er60','mv60','er240','mv240','er1440','mv1440','conf','pos','spread','base_f']
from sklearn.cluster import KMeans
A=pd.concat([o.assign(p=0),q.assign(p=1)],ignore_index=True);Z=A[F].astype(float).replace([np.inf],20).clip(-100,100);Z=Z.fillna(Z.median());Z=Z.rank(pct=True);Y=(A.pk>=1).values;dec=(A.p==1).values;e=~dec;half=e&(A.now<'2026-08-01').values;late=e&~half
print('ТИПИ (кластери за 30 ознаками), доля до 1R')
for k in(8,20):
    c=KMeans(k,n_init=4,random_state=0).fit_predict(Z);t=pd.DataFrame([(i,(c[dec]==i).sum(),Y[dec&(c==i)].mean(),(half&(c==i)).sum(),Y[half&(c==i)].mean(),Y[late&(c==i)].mean()) for i in range(k)],columns='тип n_груд груд n січлип серплист'.split()).sort_values('груд',ascending=False);print(k,'кореляція груд~решта',t.груд.corr((t['січлип']+t['серплист'])/2).round(2),'січ–лип~сер–лис',t['січлип'].corr(t['серплист']).round(2));print(t.round(3).to_string(index=False) if k==8 else t.iloc[[0,1,2,-3,-2,-1]].round(3).to_string(index=False))
# сусіди: чи схожі на профітні грудня — теж профітні (і навпаки)
from sklearn.neighbors import NearestNeighbors as NN
W=Z.values
for a,b,n in((dec,late,'вчити на грудні → сер–лис'),(late,dec,'вчити на сер–лис → грудень'),(half,late,'вчити на січ–лип → сер–лис')):
    i=NN(n_neighbors=30).fit(W[a]).kneighbors(W[b])[1];s=Y[a][i].mean(1);t=np.quantile(s,.8);print(n,f'20% найсхожіших на профітні: {Y[b][s>=t].mean():.1%} проти {Y[b].mean():.1%}')
print('\nРЕЖИМ: чи тримається «за рухом» від тижня до тижня')
A['w']=A.now.dt.to_period('W');g=((A.wt30>0)&(A.wt60>0)&(A.mv1440>0)).values;bad=((A.wt30<0)&(A.wt60<0)&(A.mv1440<0)).values
def reg(D,g,bad,y,lab):
    x=pd.DataFrame({'w':D,'g':g,'b':bad,'y':y});a=x[x.g].groupby('w').y.agg(['mean','size']);b=x[x.b].groupby('w').y.agg(['mean','size']);z=a.join(b,lsuffix='a',rsuffix='b').dropna();z=z[(z.sizea>=15)&(z.sizeb>=15)];ef=z['meana']-z['meanb']
    print(lab,'тижнів',len(ef),'середня різниця',round(ef.mean(),3));
    for n in(1,2,4,8): p=ef.rolling(n).mean().shift(1);k=p.notna();print(f'  минулі {n} тиж → наступний: кореляція {ef[k].corr(p[k]):+.2f}; після «за рухом працювало» {ef[k&(p>0)].mean():+.3f}, після «не працювало» {ef[k&(p<=0)].mean():+.3f}')
    return ef
ef=reg(A.w,g,bad,Y,'2026, усі ринки');print(ef.tail(8).round(2).to_dict())
m=pd.read_pickle('ms.pkl');yy=(m.peak>=1).values;D=m.now.dt.to_period('W');reg(D,((m.dir60>0)&(m.dir240>0)).values,((m.dir60<0)&(m.dir240<0)).values,yy,'2008–2026, 23 ринки (структура H1+H4 за нас / проти)')
