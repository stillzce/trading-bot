import numpy as np,pandas as pd,itertools,warnings;warnings.filterwarnings('ignore')
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True);N=pd.read_pickle('one1X.pkl');k=q.now>='2026-12-01';q=pd.concat([q[k],N[k]],axis=1);q=q.loc[:,~q.columns.duplicated()].copy();q['y']=(q.peak>=1)*1;print(len(q),q.y.sum(),q.now.min(),q.now.max())
q=q.sort_values(['s','sd','now']);q['mv']=((q.s!=q.s.shift())|(q.sd!=q.sd.shift())|((q.now-q.now.shift())>pd.Timedelta('6h'))).cumsum()
def B(c,v): return v.fillna(False).astype(bool)
K={};b=lambda n,v:K.__setitem__(n,v.fillna(False).astype(bool))
IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD'];US=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD']
b('індекси',q.s.isin(IX));b('індекси США',q.s.isin(US));b('форекс',q.s.isin(['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY']));b('крипта',q.s.isin(['BTCUSD','ETHUSD']));b('метали',q.s.isin(['XAU','XAGUSD','COPPERCMDUSD']));b('нафта',q.s.isin(['OIL','BRENTCMDUSD']))
b('лонг',q.sd>0);b('шорт',q.sd<0)
for f in sorted(q.f.unique()): b(f'вхід M{f}',q.f==f)
b('вхід M15+',q.f>=15);b('вхід M30+',q.f>=30)
for a,z in((0,3),(3,9),(9,12),(12,15),(15,18),(18,24),(9,18)): b(f'{a}-{z} год',q.hour.between(a,z-1))
for i,n in enumerate(['пн','вт','ср','чт','пт']): b(n,q.dow==i)
b('знято вчорашній край',q.sweep_day);b('не знято вчорашній край',~q.sweep_day.astype(bool));b('знято край тижня',q.sweep_week);b('знято Азію',q.sweep_asia);b('свіжий екстремум дня',q.fresh_day_low)
b('FVG дня',q.fvg_Dx);b('FVG дня перший дотик',q.fvg1_Dx);b('FVG H4',q.fvg_H4x);b('FVG тижня',q.fvg_Wx);b('фрактал H4',q.fr_H4x);b('фрактал D',q.fr_Dx);b('фрактал W',q.fr_Wx);b('всередині FVG проти D',q.inFVGagainst_D);b('всередині FVG проти H4',q.inFVGagainst_H4)
b('контекст дня за',q.ctx==1);b('контекст дня проти',q.ctx==-1);b('вчора закрились у наш бік',q.yday_dir>0);b('вчора проти нас',q.yday_dir<0);b('вчора сильно у наш бік',q.yday_dir>.4)
b('тренд D20 за',q.trend_d20>0);b('рух 5 днів за',q.mom5d>.5);b('рух 5 днів проти',q.mom5d<-.5)
b('стоп <0.1 дн.ходу',q.stop_atr<.1);b('стоп 0.1-0.25',q.stop_atr.between(.1,.25));b('стоп >0.25',q.stop_atr>.25);b('пролив <0.5',q.leg_day<.5);b('пролив >1',q.leg_day>1)
b('перша спроба',q.try_n==0);b('2+ спроб до того',q.try_n>=2);b('попередні вже вибило',q.failed_n>0);b('жодної вибитої',q.failed_n==0);b('SMT',q.smt);b('сусід теж зробив мін',q.both_low)
b('сильна свічка закріпу',q.disp>1.5);b('слабка свічка',q.disp<.8);b('швидко від дна <5 св',q.bars_from_low<5);b('довго від дна >15 св',q.bars_from_low>15);b('ціна вигідніша за відкриття дня',q.vs_dayopen<-.2);b('ціна вже пройшла відкриття дня',q.vs_dayopen>.2)
b('WT H1 у нашій зоні',q.wt_60<-60);b('WT H4 у нашій зоні',q.wt_240<-60);b('WT D у нашій зоні',q.wt_1440<-60);b('WT H4 перегрітий проти',q.wt_240>60);b('WT D перегрітий проти',q.wt_1440>60);b('WT H4 вже розвернувся',q.dwt_240>0);b('WT H1 вже розвернувся',q.dwt_60>0);b('WT D за нас',q.dwt_1440>0);b('WT D проти нас',q.dwt_1440<0)
b('S&P за 4 год у наш бік',q.x_SPX_4>.3);b('S&P за 4 год проти',q.x_SPX_4<-.3);b('нафта за 4 год у наш бік',q.x_OIL_4>.3);b('нафта за 4 год проти',q.x_OIL_4<-.3);b('золото за 4 год у наш бік',q.x_XAU_4>.3);b('BTC за 4 год у наш бік',q.x_BTCUSD_4>.3);b('BTC проти',q.x_BTCUSD_4<-.3);b('інші рухались проти',q.peer_1h<0)
b('спокійно',q.vol4h<.7);b('волатильно',q.vol4h>1.3);b('чисто попереду >1.5R',q.near>1.5);b('спред <=0.1R',q.cs<=.1);b('початок тижня в наш бік',q.vs_weekopen>.3);b('проти відкриття тижня',q.vs_weekopen<-.3)
y=q.y.values;mv=q.mv.values;V={n:v.values for n,v in K.items()}
def st(m): n=m.sum();g=y[m].sum();u=q[m].groupby('mv').y.first();return n,g,g/n,g/y.sum(),len(u),u.mean(),(g/n-y.mean())/np.sqrt(.25/len(u))
R=pd.DataFrame([(n,*st(v)) for n,v in V.items() if v.sum()>=25],columns='умова n добрих частка спіймано рухів частка_рух z'.split()).sort_values('z',ascending=False);print(R.head(22).round(2).to_string(index=False));print(R.tail(18).round(2).to_string(index=False))
P=[]
for a,c in itertools.combinations(V,2):
    m=V[a]&V[c]
    if m.sum()>=60: P.append((a+' + '+c,*st(m)))
P=pd.DataFrame(P,columns=R.columns).sort_values('z',ascending=False);print('\nпари',len(P));print(P.head(16).round(2).to_string(index=False))
T=[]
for t in itertools.combinations(V,3):
    m=V[t[0]]&V[t[1]]
    if m.sum()<50: continue
    m=m&V[t[2]]
    if m.sum()>=50: T.append((' + '.join(t),*st(m)))
T=pd.DataFrame(T,columns=R.columns).sort_values('z',ascending=False);print('\nтрійки',len(T));print(T.head(14).round(2).to_string(index=False))
# анти-правила: що викинути, щоб лишилось найбільше добрих (жадібно)
left=np.ones(len(q),bool);print('\nвикидаємо по черзі:')
for _ in range(7):
    best=max(((n,((y[left&v]==0).sum()-1.15*y[left&v].sum())) for n,v in V.items() if (left&v).sum()>=15),key=lambda z:z[1])
    if best[1]<=4: break
    v=V[best[0]]&left;print(f'  мінус «{best[0]}»: викинули {v.sum()} (добрих {y[v].sum()}, поганих {(1-y[v]).sum()})',end='');left&=~V[best[0]];print(f' → лишилось {left.sum()}, добрих {y[left].sum()} = {y[left].mean():.0%}')
from sklearn.tree import DecisionTreeClassifier as DT,export_text
Xb=np.column_stack(list(V.values())).astype(int);t=DT(max_depth=4,min_samples_leaf=20,random_state=0).fit(Xb,y);print(export_text(t,feature_names=list(V),show_weights=True));p=t.predict(Xb);print('дерево: взяли',p.sum(),'добрих',y[p==1].sum())
print(q.groupby(q.now.dt.strftime('%d.%m')).y.agg(['size','sum']).T.to_string())
q[['s','f','now','sd','e','sl','peak','y','mv']].to_pickle('dec552.pkl')
