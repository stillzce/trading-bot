import re,itertools,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
s=open('dec_base.py').read().replace("k=q.now>='2026-12-01'","k=q.now>='2008-01-01'");exec(s)
V={n:np.asarray(v) for n,v in V.items()};b2=lambda n,v:V.__setitem__(n,np.asarray(v.fillna(False).astype(bool)))
t=open('sd.py').read();a=t.index("b2('WT D сильно проти'");e=t.index("q['y']=");exec(t[a:e])
b2('вибитих не було',q.failed_n==0);b2('2+ вибитих',q.failed_n>=2)
q=q.reset_index(drop=True);q['c']=np.minimum(np.where(q.peak>=1,.95*q.peak,-1.),10)-q.cs;q['n1']=q.r1-q.cs;q['n3']=q.g3-q.cs;q['d']=q.now.dt.strftime('%y%m%d');dc=pd.factorize(q.d)[0];nd=dc.max()+1
P=[(q.now<'2019').values,((q.now>='2019')&(q.now<'2023')).values,(q.now>='2023').values];y=(q.peak>=1).values*1.;PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9)
def line(n,k):
    o=[]
    for m in P:
        i=k&m;v=y[i]-y[m].mean();c=np.bincount(dc[i],v,nd);w=q.c.values[i]-q.c.values[m].mean();cw=np.bincount(dc[i],w,nd);o.append(f'n={i.sum()} 1R {y[i].mean():.1%} t{c.sum()/np.sqrt((c**2).sum()):+.1f} пік {q.c.values[i].mean():+.2f} t{cw.sum()/np.sqrt((cw**2).sum()):+.1f} PF1 {PF(q.n1[i]):.2f} PF3 {PF(q.n3[i]):.2f}')
    print(f'{n:60s}',' | '.join(o))
ban=('нафта за','BTC','сетапи останній');names=[n for n in V if not n.startswith(ban) and V[n].sum()>=1500];X=np.array([V[n] for n in names]);print('умов',len(names))

I=pd.read_pickle('ind.pkl').replace([np.inf,-np.inf],np.nan);assert len(I)==len(q)
line('усі',np.ones(len(q),bool));R=[];K={}
def st(k,m,val):
    i=k&m;v=val[i]-val[m].mean();c=np.bincount(dc[i],v,nd);return val[i].mean(),c.sum()/np.sqrt((c**2).sum())
n1=q.n1.values;n3=q.n3.values
for c in I:
    e=I[c][P[0]].quantile([.1,.25,.75,.9]).values
    for nm,k in(('низ10',I[c]<=e[0]),('низ25',I[c]<=e[1]),('верх25',I[c]>=e[2]),('верх10',I[c]>=e[3])):
        k=k.values;K[c+' '+nm]=k;a=[st(k,m,y) for m in P];R.append((c+' '+nm,*[v for t in a for v in t],*[PF(n1[k&m]) for m in P],*[PF(n3[k&m]) for m in P]))
R=pd.DataFrame(R,columns='інд h1 t1 h2 t2 h3 t3 pa1 pa2 pa3 pb1 pb2 pb3'.split());print('умов з індикаторів',len(R),'кореляція t: 1→2 %.2f, 1→3 %.2f, 2→3 %.2f'%(R.t1.corr(R.t2),R.t1.corr(R.t3),R.t2.corr(R.t3)))
R['mn']=R[['t1','t2']].min(axis=1);R['mx']=R[['t1','t2']].max(axis=1);g=R.sort_values('mn',ascending=False).head(14);print('НАЙКРАЩІ за 2008-22 і що далі');print(g.round(2).to_string(index=False));g=R.sort_values('mx').head(14);print('НАЙГІРШІ (відсікати)');print(g.round(2).to_string(index=False))
# вижилі комбінації
S1=V['EMA100 D проти']&V['WT D за нас']&V['вхід M45'];S2=V['сильна свічка закріпу']&V['спред <=0.05R']&V['ціна вигідніша за відкриття дня']
print();line('S1',S1);line('S1 M30',V['EMA100 D проти']&V['WT D за нас']&V['вхід M30']);line('S1 M60',V['EMA100 D проти']&V['WT D за нас']&V['вхід M60']);line('S1 M20',V['EMA100 D проти']&V['WT D за нас']&V['вхід M20']);line('S1 усі ТФ',V['EMA100 D проти']&V['WT D за нас']);line('S2',S2);line('S2 спред<=0.1',V['сильна свічка закріпу']&V['спред <=0.1R']&V['ціна вигідніша за відкриття дня']);line('S2 без свічки',V['спред <=0.05R']&V['ціна вигідніша за відкриття дня']);line('S2 без ціни дня',V['спред <=0.05R']&V['сильна свічка закріпу'])
for n,m in(('S1',S1),('S2',S2)):
    z=q[m];print(n,z.groupby(z.now.dt.year).agg(n=('peak','size'),h=('peak',lambda v:round((v>=1).mean(),2)),n1=('n1',lambda v:round(v.sum(),1)),n3=('n3',lambda v:round(v.sum(),1))).T.to_string());print(z.groupby('s').n1.agg(['size','mean']).round(2).T.to_string(),z.groupby('sd').n1.mean().round(3).to_dict())
# індикатор + S2: чи відсікає (вибір на 1+2, перевірка на 3)
T=[]
for n,k in K.items():
    a,b,c=[S2&k&m for m in P]
    if min(a.sum(),b.sum())<150: continue
    T.append((n,a.sum(),n1[a].mean(),b.sum(),n1[b].mean(),c.sum(),n1[c].mean(),y[c].mean()))
T=pd.DataFrame(T,columns='інд n1 r1 n2 r2 n3 r3 вр3'.split());T['m']=T[['r1','r2']].min(axis=1);print('S2+індикатор');print(T.sort_values('m',ascending=False).head(12).round(3).to_string(index=False));print('середнє топ-12 у 23-26:',T.sort_values('m',ascending=False).head(12).r3.mean().round(3),'S2 без індикатора',n1[S2&P[2]].mean().round(3))
