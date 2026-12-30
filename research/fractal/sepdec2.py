s=open('sepdec.py').read();a=s.index("for lab,S,idx in(");s=s[:a].replace("(a.now>='2026-08-28')","(a.now>='2025-01-01')");exec(s)
q=dd(a);q['r']=np.logical_or.reduce([v.values for v in rules(q,['QQQ','SPY','IWM'])]);q['ym']=q.now.dt.to_period('M').astype(str);q['wk']=q.now.dt.to_period('W').astype(str);q.to_pickle('sd2.pkl')
def st(x,c): y=x[c]-x.c;return f"n{len(x)} WR {(y>0).mean():.0%} PF {y[y>0].sum()/-y[y<0].sum():.2f} {y.mean():+.3f}R t{y.sum()/np.sqrt((y.groupby(x.wk).sum()**2).sum()):+.1f}"
for n,m in(('2025 (крипта)',q.now<'2026-01-01'),('січ–серп 2026',(q.now>='2026-01-01')&(q.now<'2026-09-01')),('вер–лис',(q.now>='2026-09-01')&(q.now<'2026-12-01')),('грудень',q.now>='2026-12-01')):
    for T in(1,3,5,10): print(n,'ціль',T,'| правила',st(q[m&q.r],f'g{T}'),'| усі',st(q[m],f'g{T}'),'| спред≤0.1: правила',st(q[m&q.r&(q.c<=.1)],f'g{T}'),'решта',st(q[m&~q.r&(q.c<=.1)],f'g{T}'))
m=q.now>='2026-01-01';print({k:round((g.g5-g.c).mean(),2) for k,g in q[m&q.r].groupby('ym')});print({k:(round((g.g5-g.c).mean(),2),len(g)) for k,g in q[(q.now>='2026-09-01')&(q.now<'2026-12-01')&q.r].groupby('s')})
