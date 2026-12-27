import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('y26.py').read().split("print('=====')")[0])
def r(n,m):
    z=pos(q[m]);c,_=cap(z.c);o,_=cap(z.r3n);print(f'{n}: сетапів {int(m.sum())} угод {len(z)} вр {(z.pk>=1).mean():.0%} сер {z.c.mean():.2f} PFст {PF(z.c):.1f} ${c:,.0f} | 1R PF {PF(z.r1n):.2f} | 3R PF {PF(z.r3n):.2f} ${o:,.0f} | ≥3R {(z.pk>=3).sum()} ≥5R {(z.pk>=5).sum()} ≥10R {(z.pk>=10).sum()} ≥20R {(z.pk>=20).sum()}')
U=q.U.astype(bool);T=q.now>'2025'
for t,m in(('2026',T),('січ-сер',q.now<'2026-09-01')):
    print('==',t);r('усі',m);r('чернетка',U&m);r('К2',k2&m);r('чернетка АБО К2',(U|k2)&m);r('чернетка І К2',U&k2&m);r('К2 поза чернеткою',k2&~U&m);r('К1+К2',(k1|k2)&m)
z=pos(q[k2]);print(len(z)/51,'на тиждень');print('групи',{n:(len(x),round((x.pk>=1).mean(),2),round(x.c.mean(),2)) for n,x in(('індекси',z[z.s.isin(IX)]),('форекс',z[z.s.isin(['EURUSD','GBPUSD','AUDUSD','NZDUSD','USDJPY'])]),('метали',z[z.s.isin(['XAU','XAGUSD','COPPERCMDUSD'])]),('нафта',z[z.s.isin(['OIL','BRENTCMDUSD'])]),('крипта',z[z.s.isin(['BTCUSD','ETHUSD'])]))},z.groupby('sd').pk.agg(['size',lambda v:(v>=1).mean()]).round(2).to_dict())
print(z[z.now>='2026-12-01'][['s','f','now','sd','e','sl','pk','pos_week','day_used','stop_atr']].round(3).to_string(index=False))
print(z.sort_values('pk',ascending=False)[['s','f','now','sd','e','sl','pk','pos_week','day_used','stop_atr']].head(8).round(3).to_string(index=False))
