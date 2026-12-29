import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
import sys;sys.path[:0]=['/home/claude/wtf'];import fractal as X
q=pd.read_pickle('flow1.pkl').sort_values('t').reset_index(drop=True);q['g']=np.where(q.s.isin(['BTC','ETH','SOL']),'crypto','tradfi');q['day']=q.t//86400
cut={g:x.t.quantile(.6) for g,x in q.groupby('g')};q['tr']=q.t<q.g.map(cut)
raw=q.topacc*q.sd;q['a']=np.nan
for s,x in q.groupby('s'):
    dd=raw[x.index].groupby(x.day).mean();q.loc[x.index,'a']=[np.nan if len(h:=dd[(dd.index<d)&(dd.index>=d-60)])<20 else (h<v).mean() for v,d in zip(raw[x.index],x.day)]
q['a']=np.where(q.sd>0,q.a,1-q.a)
for k in(1,3,5,10): q[f'tr{k}']=np.nan
for s,x in q.groupby('s'):
    z=np.load(f'flow/{s}.npz');o=np.argsort(z['t']);t=z['t'][o];c=z['c'][o];lc=np.log(c)
    at=lambda y:lc[np.clip(np.searchsorted(t,y,side='right')-2,0,len(t)-1)]
    vol=pd.Series(lc[::1440]).diff().rolling(20,min_periods=8).std().shift(1).values;vt=t[::1440];v=vol[np.clip(np.searchsorted(vt,x.t)-1,0,len(vt)-1)]
    for k in(1,3,5,10): q.loc[x.index,f'tr{k}']=x.sd*(at(x.t.values)-at(x.t.values-86400*k))/(v*np.sqrt(k))
q['cost']=np.where(q.g=='tradfi',1e-4,6e-4)/q.R;Q=q[~q.a.isna()]
net=lambda x,G:np.where(x.pk>=G,G,np.where(x.open,0,-1))-x.cost.values
def line(n,x):
    s=f'{n:34s}{len(x):5d} ≥1R {(x.pk>=1).mean():.0%} ≥5R {(x.pk>=5).mean():.1%} ≥10R {(x.pk>=10).mean():.1%} спред {x.cost.median():.2f} |'
    for G in(1,3,5,10): r=net(x,G);s+=f' {G}R {r.mean():+.3f}±{r.std()/max(len(r),1)**.5:.3f}'
    r=net(x,5);e=np.cumprod(1+.01*r);print(s,f'| 5R: $1000→{1000*e[-1]:,.0f} просадка {1-(e/np.maximum.accumulate(np.r_[1,e])[1:]).min():.0%}')
for g in('tradfi','crypto'):
    for tr in(True,False):
        x=Q[(Q.g==g)&(Q.tr==tr)];n=g+(' пошук' if tr else ' ПЕРЕВІРКА');line(n+' усі',x);line(n+' проти натовпу',x[x.a<=.3]);line(n+' з натовпом',x[x.a>=.7]);y=x[x.cost<=.1];line(n+' проти, спред≤0.1R',y[y.a<=.3]);line(n+' усі, спред≤0.1R',y)
T=Q[Q.g=='tradfi'];C=T[T.a<=.3];print('по ринках');[line(s,x) for s,x in C.groupby('s')]
T=T.assign(m=pd.to_datetime(T.t,unit='s').dt.strftime('%m.%y'));print('по місяцях ≥5R: проти / з натовпом');print(pd.DataFrame({'n':T[T.a<=.3].groupby('m').size(),'проти':T[T.a<=.3].groupby('m').pk.apply(lambda p:(p>=5).mean()),'з':T[T.a>=.7].groupby('m').pk.apply(lambda p:(p>=5).mean()),'R5 проти':T[T.a<=.3].groupby('m').apply(lambda x:net(x,5).sum()),'R5 усі':T.groupby('m').apply(lambda x:net(x,5).sum()),'t':T.groupby('m').t.min()}).sort_values('t').drop(columns='t').round(2).to_string())
print('зв’язок натовпу з трендом',{k:round(T.a.corr(T[f'tr{k}'],method='spearman'),2) for k in(1,3,5,10)})
for k in(1,3,5,10):
    for tr in(True,False): x=T[T.tr==tr];print(k,'д','пошук' if tr else 'ПЕРЕВ',f"за трендом ≥5R {(x.pk[x[f'tr{k}']>.5]>=5).mean():.1%} проти {(x.pk[x[f'tr{k}']<-.5]>=5).mean():.1%}")
print('усередині одного тренду (3 дні): проти натовпу / з ним');
for n,m in(('за трендом',T.tr3>0),('проти тренду',T.tr3<=0)): x=T[m];print(n,len(x),f'{(x.pk[x.a<=.3]>=5).mean():.1%} / {(x.pk[x.a>=.7]>=5).mean():.1%}')
q.to_pickle('flow4.pkl')
