import numpy as np,pandas as pd
q=pd.read_pickle('year.pkl');q=q[q.now>='2026-12-01'].sort_values(['s','sd','now']).copy();q['r']=(q.e-q.sl).abs();q['atr']=q.r/q.stop_atr
# те саме дно = той самий ринок і бік, стоп на тому самому рівні (різниця < 3% денного ходу)
g=[];n=0;L={}
for x in q.itertuples():
    m=None
    for (i,sl,t) in reversed(L.get((x.s,x.sd),[])):
        if abs(x.sl-sl)<=.03*x.atr and x.now-t<=pd.Timedelta('48h'): m=i;break
    if m is None: n+=1;m=n
    L.setdefault((x.s,x.sd),[]).append((m,x.sl,x.now));g.append(m)
q['dno']=g;sz=q.groupby('dno').size();print('сетапів',len(q),'≥1R',(q.pk>=1).sum(),'| різних днищ',n,'| на скількох ТФ/сигналах',sz.value_counts().sort_index().to_dict(),'| повторів',len(q)-n)
PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9);cap=lambda r:1000*np.prod(1+.01*np.asarray(r))
def dd(r): e=np.r_[1000,1000*(1+.01*np.asarray(r)).cumprod()];return (1-e/np.maximum.accumulate(e)).max()
def rep(t,z):
    z=z.sort_values('now');c=np.where(z.pk>=1,.95*z.pk,-1)-z.cs;c=pd.Series(c);print(f'\n{t}: угод {len(z)} ≥1R {(z.pk>=1).sum()} ({(z.pk>=1).mean():.0%}) макс {z.pk.max():.1f} пік: сума {c.sum():+.0f} PF {PF(c):.1f} ${cap(c):,.0f}')
    for a in('t1','t3','t5','t10'): r=z[a]-z.cs;print('   ',a,f'вр {(r>0).mean():.0%} R {r.sum():+.1f} PF {PF(r):.2f} ${cap(r):,.0f} просадка {dd(r):.0%}')
    print('    без спреду 1R:',round(z.t1.sum(),1),'спред разом R',round(z.cs.sum(),1),'медіана',round(z.cs.median(),2))
    print('    ',{k:int((z.pk>=k).sum()) for k in(1,2,3,5,10,20)})
rep('усі 552 як є',q);F=q.groupby('dno').head(1);rep('перший сигнал дна',F);H=q.sort_values('f').groupby('dno').tail(1);rep('найстарший ТФ дна',H);rep('останній сигнал дна',q.groupby('dno').tail(1))
# лише якщо попередня угода в цей бік уже закрита (стоп) — одна позиція
k=[];
for _,h in F.groupby(['s','sd']):
    f=pd.Timestamp('2000-01-01')
    for x in h.itertuples():
        if x.now>=f: k.append(x.Index);f=min(pd.Timestamp(x.out),x.now+pd.Timedelta('48h'))
O=F.loc[k];rep('одне дно + одна позиція на ринок і бік',O)
b=q.groupby('dno').pk.agg(['size','min','max']);m=b[b['size']>1];print('\nднища з кількома сигналами',len(m),'| результат розійшовся (один ≥1R, інший ні)',((m['min']<1)&(m['max']>=1)).sum())
ex=q[q.dno.isin(sz[sz>=4].index)];print(ex[['s','f','now','sd','e','sl','pk','dno']].sort_values(['dno','now']).head(14).round(3).to_string(index=False))
# один ринок-група в той самий час
F2=O.sort_values('now');US=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD'];z=F2[F2.s.isin(US)];c=0;last={}
for x in z.itertuples():
    if x.sd in last and x.now-last[x.sd]<=pd.Timedelta('60min'): c+=1
    last[x.sd]=x.now
print('схожі одночасні на індексах США',c,'з',len(z));O.sort_values('now')[['s','f','now','sd','e','sl','pk','t1','t3','cs']].to_csv('dec_uniq.csv',index=False)
