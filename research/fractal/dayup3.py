import numpy as np,pandas as pd
q=pd.read_pickle('dayup2.pkl');IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD']
z=q[q.s.isin(IX)&(q.sd>0)].copy();z['y']=z.now.dt.year
print('індекси лонг H4+ по роках: n, 3R нетто, монетка');print(z.groupby('y').agg(n=('g3','size'),g3=('g3','mean'),k3=('k3','mean'),g1=('g1','mean'),rev=('rev','mean')).round(2).T.to_string())
print(z.groupby('s').agg(n=('g3','size'),g3=('g3','mean'),k3=('k3','mean')).round(2).T.to_string());print(z.groupby('f').agg(n=('g3','size'),g3=('g3','mean'),k3=('k3','mean')).round(2).T.to_string())
def tt(v,w): c=(v).groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
w=z.now.dt.strftime('%Y%W');print('t проти нуля',round(tt(z.g3,w),2),'t проти монетки',round(tt(z.g3-z.k3,w),2),'PF',round(z.g3[z.g3>0].sum()/-z.g3[z.g3<0].sum(),2))
for a,b in((2008,2016),(2017,2020),(2021,2023),(2024,2026)): k=z[z.y.between(a,b)];print(a,b,len(k),'3R %.2f монетка %.2f rev %.2f 1R %.0f%%/%.0f%%'%(k.g3.mean(),k.k3.mean(),k.rev.mean(),k.hit.mean()*100,k.khit.mean()*100),'t',round(tt(k.g3-k.k3,k.now.dt.strftime('%Y%W')),1))
# один рух на групу: якщо кілька індексів дали сигнал того ж дня, беремо перший
u=z.sort_values('now').groupby(z.now.dt.normalize()).head(1);print('1 сигнал на день: n',len(u),'3R',round(u.g3.mean(),3),'монетка',round(u.k3.mean(),3))
h=pd.read_pickle('htf.pkl');h['n3']=h.g3-h.cs;h['ix']=h.s.isin(IX);print('молодші ТФ (індекси лонг / шорт):')
for f,y in h[h.ix].groupby('f'):
    print(f,*[f"{n}: {len(k)} 1R {(k.r1>0).mean():.1%} брутто {k.g3.mean():+.3f} нетто {k.n3.mean():+.3f}" for n,k in(('лонг',y[y.sd>0]),('шорт',y[y.sd<0]),('лонг 23-26',y[(y.sd>0)&(y.now>='2023')]))],sep=' | ')
