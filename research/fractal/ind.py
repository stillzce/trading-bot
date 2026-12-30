# НЕЗАЛЕЖНА перевірка: січ 2025 – сер 2026, ті самі правила, нічого не підбираємо
import pickle,numpy as np,pandas as pd,gc
from msf import hold2
from msp import hold
from msr import pf
MK=['BTC','ETH','SOL','PAXG','XAG','CL','SPY','QQQ','EWJ','IWM','TSLA','AMZN','MSTR','NVDA','GOOGL','META','AAPL'];GR={'BTC':'крипта','ETH':'крипта','SOL':'крипта','PAXG':'метали/нафта','XAG':'метали/нафта','CL':'метали/нафта','SPY':'індекси','QQQ':'індекси','EWJ':'індекси','IWM':'індекси'}
q0=pd.read_pickle('sd2.pkl');bp=(q0.c*q0.R/q0.e*1e4).groupby(q0.s).median();out=[]
for s in MK:
    rows,E=pickle.load(open(f'ms_ind_{s}.pkl','rb'));b=E[(E.typ==0)&(((E.m==60)&(E.pk>=1)&(E.pk<6))|((E.m==300)&(E.pk>=6)))].groupby('tid').k.min();x9=E[(E.typ==1)&(E.base>=900)&(E.pk>=1)].groupby('tid').k.min()
    for r in rows:
        r['swR']=(3. if s in('BTC','ETH','SOL') else 2.)*r['spr']/bp[s];y,k=hold(r,2,72,b.get(r['tid'],10**9));z,k2=hold2(r,ex=x9.get(r['tid'],10**9))
        out.append(dict(s=s,g=GR.get(s,'акції'),u=r['u'],sd=r['sd'],core=r['core'],knife=r['knife'],lp=r['lp'],lc=r['lc'],e900=r['e900'],e3600=r['e3600'],y=y,z=z,t1=r['u']+r['tt'][k],t2=r['u']+r['tt'][k2],peak=r['peak']))
    del rows,E;gc.collect()
d=pd.DataFrame(out);d['mo']=pd.to_datetime(d.u,unit='s').dt.strftime('%y-%m');d.to_pickle('ind.pkl')
def s(q,c='y'):
    y=q[c].values
    if len(y)<15: return f'n{len(y)}'
    w=pd.Series(y).groupby((q.u//86400).values).sum();return f'n{len(y):5d} {y.mean():+.3f} PF{pf(y):.2f} WR{(y>0).mean():.0%} t{y.sum()/np.sqrt((w**2).sum()):+.1f} без3 {np.sort(y)[:-3].mean():+.2f}'
K=(d.core==1)&~d.knife;A=(d.core==0)&(d.lp>=0)&(d.lc>0);O=(d.core==0)&~((d.lp>=0)&(d.lc>0))
print('місяці',d.mo.value_counts().sort_index().to_dict())
print('ПЕРШІ усі       ',s(d[K]));print('  M15 за нас    ',s(d[K&(d.e900>0)]));print('  M15 проти     ',s(d[K&(d.e900<=0)]))
print('ДОБОРИ за плюс. ',s(d[A],'z'));print('  решта         ',s(d[O],'z'))
for g,x in d.groupby('g'):
    i=x.index;print(g,'| перші',s(x[K[i]]),'| M15 за',s(x[K[i]&(x.e900>0)]),'| M15 пр',s(x[K[i]&(x.e900<=0)]),'\n     добори',s(x[A[i]],'z'),'| решта',s(x[O[i]],'z'))
for m,x in d.groupby('mo'):
    i=x.index;print(m,'перші',s(x[K[i]&(x.e900>0)])[:24],'добори',s(x[A[i]],'z')[:24],'решта',s(x[O[i]],'z')[:24])
