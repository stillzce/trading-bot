import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from chain3 import *
z=Z['перший сигнал'];h=Z['коли дно на H1+'];z=z[z.now>='2026'];h=h[h.now>='2026']
def rep(n,x):
    x=x.sort_values('now');E={k:1000. for k in('n1','n3','n10','c')};T=[]
    for m,g in x.groupby(x.now.dt.month):
        for k in E: E[k]*=np.prod(1+.01*g[k])
        T.append((m,len(g),int(g.y.sum()),round(g.y.mean()*100),round(E['n1']),round(g.n3.sum(),1),round(E['n3']),round(E['n10']),round(g.c.sum()),f"{E['c']:,.0f}",round(.95*g.pk.max(),1)))
    print('\n',n,'угод',len(x),f'вр {x.y.mean():.0%}',{k:(round(PF(x[k]),2),f'дд{dd(x[k]):.0%}') for k in E});print(pd.DataFrame(T,columns='міс угод 1R+ вр $1R R3 $3R $10R Rпік $пік макс'.split()).to_string(index=False))
rep('уся мульти-ТФ логіка',z);rep('дно H1+',h);rep('дно H1+ + свіжа зона D + спред<=0.1',h[fz(h)&(h.cs<=.1)]);rep('свіжа зона D + спред<=0.1, будь-яке дно',z[fz(z)&(z.cs<=.1)])
print('=====')
for n,x in (('уся',z),('дно H1+',h),('уся, спред<=0.1',z[z.cs<=.1])):
    T=[]
    for m,g in x.sort_values('now').groupby(x.now.dt.month): T.append((m,len(g),int(g.y.sum()),round(g.y.mean()*100),round(cash(g.n1)),round(cash(g.n3)),round(cash(g.n10)),round(cash(g.r3)),round(g.c.sum()),f'{cash(g.c):,.0f}',round(PF(g.c),1),round(PF(g.n3),2)))
    print(n,len(x),'PF без спреду 1R/3R/10R',[round(PF(x[k]),2) for k in('r1','r3','r10')],'зі спредом',[round(PF(x[k]),2) for k in('n1','n3','n10','c')],'спред медіана',round(x.cs.median(),2),'сер',round(x.cs.mean(),2),'разом R',round(x.cs.sum()),'1R без спреду R',round(x.r1.sum()),'3R',round(x.r3.sum()),'рік $',[round(cash(x.sort_values('now')[k])) for k in('n1','n3','n10')]);print(pd.DataFrame(T,columns='міс угод 1R+ вр $1R $3R $10R $3R_без_спреду Rпік $пік PFпік PF3'.split()).to_string(index=False))
