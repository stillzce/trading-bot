import numpy as np,pandas as pd
yr=pd.read_pickle('year.pkl');s=pd.read_pickle('sd_q.pkl')
def pos(z):
    k=[]
    for _,g in z.groupby(['s','sd']):
        free=pd.Timestamp('2025-01-01')
        for x in g.sort_values('now').itertuples():
            if x.now<free: continue
            free=min(pd.Timestamp(x.out),x.now+pd.Timedelta('48h'));k.append(x.Index)
    return z.loc[k].sort_values('now')
def rep(n,z,risk=.01):
    z=pos(z);out=[]
    for t,nm in(('t1','1R'),('t3','3R'),('t5','5R'),('t10','10R'),('ст','стеля-5%')):
        r=(np.where(z.pk>=1,.95*z.pk,-1.)-z.cs) if t=='ст' else (z[t]-z.cs);r=pd.Series(np.asarray(r));e=(1+risk*r).cumprod();dd=(1-e/np.maximum(e.cummax(),1)).max();out.append(f'{nm}: вр {(r>0).mean():.0%} PF {r[r>0].sum()/-r[r<0].sum():.2f} R {r.sum():+.0f} $1000→{1000*e.iloc[-1]:,.0f} (просадка {dd:.0%})')
    print(f'{n} | угод {len(z)} ≥1R {(z.pk>=1).mean():.0%}\n    '+'\n    '.join(out))
rep('ЧЕРНЕТКА, весь 2026',yr[yr.U]);rep('ЧЕРНЕТКА, вер-груд',yr[yr.U&(yr.now>='2026-09-01')]);rep('ЧЕРНЕТКА, вер-лис',yr[yr.U&(yr.now>='2026-09-01')&(yr.now<'2026-12-01')]);rep('УСІ сетапи, вер-груд',yr[yr.now>='2026-09-01']);rep('УСІ, 2026',yr)
IX=['SPX','NAS','USA30IDXUSD','USSC2000IDXUSD','DAX','EUSIDXEUR','FRAIDXEUR','GBRIDXGBP','JP225','HKGIDXHKD','AUSIDXAUD'];b=lambda c:s[c].fillna(False).astype(bool)
C1=s[s.s.isin(IX)&b('sweep_day')&b('both_low')];C2=s[s.stop_atr.between(.1,.25)&s.pos_week.between(.3,.7)&(s.day_used>.8)];C3=s[(s.sd<0)&(s.try_n==0)&(s.dwt_1440<-8)];C4=s[(s.try_n==0)&(s.dwt_1440<-8)]
for n,c in(('К1 індекси+знято вчора+сусід теж',C1),('К2 середина тижня+день пройшов+стоп .1-.25',C2),('К3 шорт+перша+WT D сильно проти',C3),('К3 без «шорт» (обидва боки)',C4)):
    print('місяці',c.groupby(c.now.dt.month).y.agg(['size','mean']).round(2).T.values.tolist(),'боки',c.groupby('sd').y.agg(['size','mean']).round(2).to_dict('index'));rep(n,c)
