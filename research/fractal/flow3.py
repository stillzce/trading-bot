import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('flow1.pkl').sort_values('t').reset_index(drop=True);q['g']=np.where(q.s.isin(['BTC','ETH','SOL']),'crypto','tradfi')
q['y1']=(q.pk>=1)*1.;q['y5']=(q.pk>=5)*1.;cut={g:x.t.quantile(.6) for g,x in q.groupby('g')};q['tr']=q.t<q.g.map(cut)
print('бік:',q.groupby(['g','tr','sd'])[['y1','y5']].mean().round(3).to_string())
q['day']=q.t//86400
def T(net,d):  # t з кластером по днях
    a=pd.Series(net).groupby(d).agg(['sum','count']);m=np.sum(a['sum'])/np.sum(a['count']);return m,m/(np.sqrt(((a['sum']-m*a['count'])**2).sum())/a['count'].sum())
for col in('topacc','crowd','toppos'):
    raw=q[col]*q.sd                                   # сам рівень натовпу, без боку
    pr=pd.Series(np.nan,q.index)
    for (s,),x in q.groupby(['s']):
        dd=raw[x.index].groupby(q.day[x.index]).mean();rk=dd.rolling(60,min_periods=20).rank(pct=True).shift(0);   # ранг дня проти 60 днів
        r=raw[x.index];pr[x.index]=[np.nan if len(h:=dd[(dd.index<d)&(dd.index>=d-60)])<20 else (h<v).mean() for v,d in zip(r,q.day[x.index])]
    agree=np.where(q.sd>0,pr,1-pr)                    # 1 = заходимо разом із натовпом (відносно його норми)
    print('\n',col)
    for g in('tradfi','crypto','усі'):
        for tr in(True,False):
            m=(q.tr==tr)&~np.isnan(agree)&((q.g==g)|(g=='усі'));a=agree[m];x=q[m];y=x.y5-x.groupby('sd').y5.transform('mean');y1=x.y1-x.groupby('sd').y1.transform('mean')
            hi,lo=a>=.7,a<=.3
            sg=np.where(lo,1.,np.where(hi,-1.,0));k=sg!=0
            m5,t5=T((y*sg)[k].values*2,x.day[k].values);m1,t1=T((y1*sg)[k].values*2,x.day[k].values)
            print(f"{g:7s}{'пошук' if tr else 'ПЕРЕВІРКА':10s} проти натовпу {lo.sum()} ≥1R {x.y1[lo].mean():.1%} ≥5R {x.y5[lo].mean():.1%} | з натовпом {hi.sum()} ≥1R {x.y1[hi].mean():.1%} ≥5R {x.y5[hi].mean():.1%} | різниця без боку ≥1R {m1:+.3f} (t {t1:.1f}) ≥5R {m5:+.3f} (t {t5:.1f})")
