import pandas as pd,numpy as np
from left_an import b,a,E
from exl import N
FX=['EURUSD','GBPUSD','AUDUSD','USDJPY'];big=b.peak>=10
print('=====2')
for c in('stop_atr','leg_day','trend_d20','room_day_R','vol4h','f','cs'): print(f"{c:12s} медіана великі {b.loc[big,c].median():.3f} решта {b.loc[~big,c].median():.3f}")
print('частка ≥10R за розміром стопа, 5 рівних груп:',b.groupby(pd.qcut(b.stop_atr,5)).peak.agg(lambda v:(v>=10).mean()).round(3).to_dict())
def st(t,q,z=None):
    if len(q)<60: print(t,len(q));return
    o=[f"{t:46s} n={len(q):6d} ≥5R {(q.peak>=5).mean():.1%} ≥10R {(q.peak>=10).mean():.1%}"]
    for k in('g3','g5','g10'):
        n=q.assign(x=q[k]-q.cs);o.append(f"{k[1:]}R {E(q,k)[0]:+.3f}→{E(n,'x')[0]:+.3f} (t{E(n,'x')[1]:+.1f})")
    print(' | '.join(o))
sd=b.sweep_day.astype(bool);h4=b.fr_H4.astype(bool);cheap=b.cs<=.05;yr=b.now.dt.year
for t,m in(('усі',sd|True),('знято вчорашній',sd),('знято фрактал H4',h4),('обидва',sd&h4),('жодного',~sd&~h4)):
    st(t,b[m]);st('   спред ≤0.05R',b[m&cheap])
m=sd&h4&cheap;print('обидва + дешево')
for y0,y1 in((2004,2013),(2013,2019),(2019,2023),(2023,2027)): st(f'   {y0}-{y1-1}',b[m&(yr>=y0)&(yr<y1)])
for t,g in(('форекс',b.s.isin(FX)),('крипта',b.s.isin(['BTCUSD','ETHUSD'])),('індекси, сировина',~b.s.isin(FX+['BTCUSD','ETHUSD'])),('старі 11',~b.s.isin(N)),('нові 12',b.s.isin(N))): st('   '+t,b[m&g])
q=b[m];g=(q.g5-q.cs).groupby(q.s).agg(['size','mean']);print('ринків у плюсі',(g['mean']>0).sum(),'з',len(g));print(g.round(2).T.to_string())
sa=a.sweep_day.astype(bool);ha=a.fr_H4.astype(bool);st('2026 M1 вчорашній',a[sa]);st('2026 M1 H4',a[ha]);st('2026 M1 обидва',a[sa&ha])
