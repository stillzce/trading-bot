s=open('sepdec.py').read();a=s.index("sp={};px={}");exec(s[:a])
q=pd.read_pickle('sd2.pkl');oos=q.now<'2026-12-01'
def T(y,w): return f"{y.mean():+.3f} t{y.sum()/np.sqrt((y.groupby(w).sum()**2).sum()):+.1f}"
def D(x,m,c,k=1):
    a,b=x[m],x[~m];ya,yb=a[c]-k*a.c,b[c]-k*b.c;z=pd.concat([(ya-ya.mean())/len(a),-(yb-yb.mean())/len(b)]);z=z.groupby(x.wk[z.index]).sum();return (ya.mean()-yb.mean())/np.sqrt((z**2).sum())
print('ПОЗА ГРУДНЕМ (2025 – лис 2026), 22 ринки')
for cap in(.05,.1,.2,9):
    x=q[oos&(q.c<=cap)]
    for c in('g3','g5','g10'): print('витрати ≤',cap,c,'правила',x.r.sum(),T(x[x.r][c]-x[x.r].c,x[x.r].wk),'| решта',T(x[~x.r][c]-x[~x.r].c,x[~x.r].wk),'| різниця t',round(D(x,x.r,c),1),'| витрати ×2:',T(x[x.r][c]-2*x[x.r].c,x[x.r].wk))
x=q[oos&(q.c<=.1)]
for i,v in enumerate(rules(x,['QQQ','SPY','IWM'])): a=x[v.values];print('правило',i+1,len(a),'5R',T(a.g5-a.c,a.wk),'10R',T(a.g10-a.c,a.wk))
print({k:(round((g.g5-g.c).mean(),2),len(g)) for k,g in x[x.r].groupby('s')})
o=pd.read_pickle('t5_old.pkl');o=o[o.g1.notna()].reset_index(drop=True);o['spr']=o.cs;o['c']=o.cs;o['wk']=pd.to_datetime(o.rt).dt.to_period('W').astype(str);R=rules(o.assign(now=o.now),[]);R=[r for i,r in enumerate(R) if i!=5];o['r']=np.logical_or.reduce([v.values for v in R]);Y=pd.to_datetime(o.rt).dt.year
print('\n2008–2026, 23 ринки, M5 у ролі M1 (без правила 6)')
for n,g in(('усе',Y>0),('–2015',Y<=2015),('16–19',Y.between(2016,2019)),('20–22',Y.between(2020,2022)),('23–26',Y>=2023)):
    x=o[g&(o.c<=.1)];print(n,x.r.sum(),*(f"{c} правила {T(x[x.r][c]-x[x.r].c,x[x.r].wk)} решта {T(x[~x.r][c]-x[~x.r].c,x[~x.r].wk)} різниця t {D(x,x.r,c):.1f} |" for c in('g3','g5','g10')))
