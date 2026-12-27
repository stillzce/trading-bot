import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('adapt2.py').read().split("rep('усі'")[0])
def mon(n,k):
    z=pos(A[k&T]);e=1000.
    for m,x in z.groupby(z.now.dt.month): e*=np.prod(1+.01*x.c);print(n,m,'угод',len(x),'≥1R',int((x.pk>=1).sum()),f'{(x.pk>=1).mean():.0%}','PF',round(PF(x.c),1),'R',round(x.c.sum()),'макс',round(.95*x.pk.max()),'рахунок',round(e),'| 1R',round(x.r1.sum(),1),'3R',round(x.r3.sum(),1))
    print('   ',{t:int((z.pk>=t).sum()) for t in(1,3,5,10,20)},'ринків',z.s.nunique())
k=pick('p_схожі з вер',.25);mon('АДАПТ',k);mon('УСІ',pd.Series(True,A.index));z=pos(A[k&T]);z[['s','f','now','sd','e','sl','pk','p_схожі з вер']].to_csv('adapt_trades.csv',index=False)
