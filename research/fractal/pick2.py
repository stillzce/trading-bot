import numpy as np,pandas as pd,panic
from multiprocessing import Pool
q=pd.read_pickle('nctx.pkl');q=q[q.bars_from_low.notna()].sort_values('now').reset_index(drop=True);R=pd.read_pickle('cut2.pkl');P=R['P'];T=R['T']
k=P>T[.9];U=q[k].copy();U['m98']=(P>T[.98])[k];U['m95']=(P>T[.95])[k];panic.U=U;tt=panic.tt
if __name__=='__main__':
    with Pool(2) as p: z=pd.concat(p.map(panic.one,panic.SS,chunksize=1))
    z=z[z.p3.notna()].sort_values('now');z['yr']=z.now.dt.year;z['w']=z.now.dt.strftime('%G%V');z.to_pickle('pick2.pkl')
    for nm,m in(('98%',z.m98),('95%',z.m95),('90%',z.m95|True)):
        v=z[m];u=v[~(v.groupby(['s','sd']).now.diff()<pd.Timedelta('24h'))]
        for t,x in(('усі',v),('без повторів',u)):
            for cm in(1,2):
                n=x.p3-cm*x.cs;d=x.p3-x.k3;P4=[x.yr<2020,x.yr.between(2020,2022),x.yr>=2023]
                print(nm,t,f'спред x{cm}: n={len(x)} 1R {x.h1.mean():.1%} (випадковий поруч {x.kh.mean():.1%}) 1R-ціль {(x.p1-cm*x.cs).mean():+.3f} 3R {n.mean():+.3f} t тиж {tt(n,x.w):+.1f} | випадковий поруч {(x.k3-cm*x.cs).mean():+.3f}, різниця {d.mean():+.3f} t {tt(d,x.w):+.1f} | періоди',[(int(p.sum()),round(n[p].mean(),2)) for p in P4],f'трим {x.hold.median():.1f} дн, стоп {x.stop_atr.median():.2f} ден.ходу')
        if nm!='90%':
            n=u.p3-u.cs;print(n.groupby(u.yr).agg(['size','mean']).round(2).T.to_string());e=n.cumsum();print('PF %.2f просадка %.0fR серія мінусів %d сума %.0fR'%(n[n>0].sum()/-n[n<0].sum(),(e.cummax()-e).max(),(n<=0).astype(int).groupby((n>0).cumsum()).sum().max(),e.iloc[-1]));g=n.groupby(u.s).agg(['size','mean']);print('ринків у плюсі',(g['mean']>0).sum(),'з',len(g))
