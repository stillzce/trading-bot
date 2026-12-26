import numpy as np,pandas as pd
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True);q['yr']=q.now.dt.year;q['w']=q.now.dt.strftime('%G%V');R=pd.read_pickle('one2.pkl');C=(.9,.95,.98,.99,.995)
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
def sel(P,c,uni=None):   # поріг = квантиль прогнозів минулого року (теж позавибіркових)
    k=np.zeros(len(P),bool);u=np.ones(len(P),bool) if uni is None else uni
    for Y in range(2016,2027): k|=(q.yr.values==Y)&u&(P>np.nanquantile(P[(q.yr.values==Y-1)&u],c))
    return k
def line(t,P,y,uni=None):
    print(t,' | '.join(f'{c:.1%}: n={k.sum()} 1R {y[k].mean():.1%} (з 23 {y[k&(q.yr.values>=2023)].mean():.1%})' for c in C for k in[sel(P,c,uni)]))
for (s,m),P,y in R: line(f'{m} {s}',P,y)
ch=(q.cs<=.1).values
for m in('new','old'):
    P=np.mean([r[1] for r in R if r[0][1]==m],0);y=[r for r in R if r[0][1]==m][0][2]
    print();line(f'СЕРЕДНЄ {m}',P,y);line(f'{m} лише спред<=0.1R',P,y,ch)
    for c in(.98,.99,.995):
        v=q[sel(P,c,ch)];v=v.assign(y=y[sel(P,c,ch)],n=(np.where(v.r1>0,1,-1)-v.cs));u=v[~(v.groupby(['s','sd']).now.diff()<pd.Timedelta('24h'))];b=(u.r1>0).mean();se=np.sqrt(.25/len(u))
        print(f'  {c:.1%} дешевий спред, без повторів n={len(u)} 1R {b:.1%} ±{1.96*se:.1%} нетто 1R {u.n.mean():+.3f} t{tt(u.n,u.w):+.1f}',u.groupby('yr').y.agg(['size','mean']).round(2).T.values.tolist())
P=np.mean([r[1] for r in R if r[0][1]=='new'],0);np.save('one_P.npy',P)
# поєднання з минулим фільтром
B=pd.read_pickle('cut2.pkl')
for c0 in(.9,.95,.98):
    k0=B['P']>B['T'][c0]
    for c in(.5,.8,.9):
        k=k0&sel(P,c);v=q[k];u=v[~(v.groupby(['s','sd']).now.diff()<pd.Timedelta('24h'))]
        if len(u)>50: print(f'старий {c0:.0%} + новий {c:.0%}: n={len(u)} 1R {(u.r1>0).mean():.1%} (до 23 {(u.r1[u.yr<2023]>0).mean():.1%}, з 23 {(u.r1[u.yr>=2023]>0).mean():.1%}, n {(u.yr>=2023).sum()}) нетто 1R {(np.where(u.r1>0,1,-1)-u.cs).mean():+.3f}')
