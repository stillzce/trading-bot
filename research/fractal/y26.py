import numpy as np,pandas as pd
q=pd.read_pickle('year.pkl').sort_values('now');b=lambda c:q[c].fillna(False).astype(bool)
IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD']
k1=q.s.isin(IX)&b('sweep_day')&b('both_low');k2=q.stop_atr.between(.1,.25)&q.pos_week.between(.3,.7)&(q.day_used>.8)
def pos(z):
    k=[]
    for _,g in z.groupby(['s','sd']):
        free=pd.Timestamp('2025-01-01')
        for x in g.itertuples():
            if x.now<free: continue
            free=min(pd.Timestamp(x.out),x.now+pd.Timedelta('48h'));k.append(x.Index)
    return z.loc[k].sort_values('now')
q['c']=np.where(q.pk>=1,.95*q.pk,-1.)-q.cs;q['r1n']=q.t1-q.cs;q['r3n']=q.t3-q.cs
PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9)
def cap(r,f=.01): e=1000*(1+f*np.asarray(r)).cumprod();e0=np.r_[1000,e];return e[-1],(1-e0/np.maximum.accumulate(e0)).max()
allp=pos(q);rg=np.random.default_rng(0)
for n,k in(('РАЗОМ К1+К2',k1|k2),('К1',k1),('К2',k2)):
    z=pos(q[k]);print('\n#####',n)
    for t,m in(('2026 весь',z.now>'2025'),('СІЧ-СЕР (не бачила)',z.now<'2026-09-01'),('ВЕР-ГРУД (підбирали)',z.now>='2026-09-01')):
        x=z[m];a=allp[(allp.now<'2026-09-01') if 'СЕР' in t else (allp.now>='2026-09-01') if 'ГРУД' in t else allp.now>'2025'];rnd=[cap(a.c.values[np.sort(rg.choice(len(a),len(x),replace=False))])[0] for _ in range(2000)]
        c,dc=cap(x.c);o,do=cap(x.r1n);h,dh=cap(x.r3n);print(f'{t}: угод {len(x)}, вінрейт {(x.pk>=1).mean():.1%}, стеля-5%: R {x.c.sum():+.0f} сер {x.c.mean():+.2f} PF {PF(x.c):.2f} $1000→{c:,.0f} просадка {dc:.0%} макс {.95*x.pk.max():.0f}R | випадкові стільки ж: медіана ${np.median(rnd):,.0f}, гірші за нас {np.mean(np.array(rnd)<c):.0%} | ціль 1R PF {PF(x.r1n):.2f} ${o:,.0f} просадка {do:.0%} | 3R PF {PF(x.r3n):.2f} ${h:,.0f}')
    if n.startswith('РАЗОМ'):
        e=1000.;e1=1000.;T=[]
        for mo,x in z.groupby(z.now.dt.month):
            e*=np.prod(1+.01*x.c);e1*=np.prod(1+.01*x.r1n);T.append((mo,len(x),int((x.pk>=1).sum()),round((x.pk>=1).mean()*100),round(x.c.sum()),round(PF(x.c),1),round(e),round(.95*x.pk.max(),1),round(x.r1n.sum(),1),round(PF(x.r1n),2),round(e1)))
        print(pd.DataFrame(T,columns='міс угод дали1R вр R_стеля PF_стеля рахунок макс R_1 PF_1 рахунок_1R'.split()).to_string(index=False));z[['s','f','now','sd','e','sl','pk','cs','c','t1']].to_csv('y26_trades.csv',index=False)
a=allp;print('\nУСІ 2026 вр',(a.pk>=1).mean(),'PF стеля',PF(a.c))
print('=====')
old=q.now<'2026-09-01';S=q.stop_atr.between(.1,.25);z=pos(q[k2&old]);a=pos(q[S&old]);print('той самий стоп без інших умов: n',len(a),'вр',round((a.pk>=1).mean(),3),'сер стеля',round(a.c.mean(),2));r=[a.c.values[rg.choice(len(a),len(z),replace=False)].mean() for _ in range(5000)];h=[(a.pk.values[rg.choice(len(a),len(z),replace=False)]>=1).mean() for _ in range(5000)];print('К2 сер',round(z.c.mean(),2),'гірші',np.mean(np.array(r)<z.c.mean()),'вр гірші',np.mean(np.array(h)<(z.pk>=1).mean()));print('без 5 найбільших',round(z.c.sort_values()[:-5].mean(),2),'усі без 5*',round(a.c.sort_values()[:-int(5*len(a)/len(z))].mean(),2));z=pos(q[k2])
print(z.groupby(z.now.dt.month).agg(n=('pk','size'),h=('pk',lambda v:round((v>=1).mean(),2)),c=('c',lambda v:round(v.sum())),r1=('r1n',lambda v:round(v.sum(),1)),r3=('r3n',lambda v:round(v.sum(),1))).T.to_string());print({t:round((z.pk>=t).mean(),2) for t in(1,2,3,5,10)})
