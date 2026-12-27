from chain2 import *
import panic
from multiprocessing import Pool
fz=lambda z:(z.fvg11440>0)|(z.ob11440>0);cash=lambda r:1000*np.prod(1+.01*np.asarray(r))
def dd(r): e=np.r_[1000,1000*(1+.01*np.asarray(r)).cumprod()];return (1-e/np.maximum.accumulate(e)).max()
if __name__=='__main__':
    z=Z['перший сигнал'];rows=[('свіжа зона D',fz(z)),('+ спред<=0.1',fz(z)&(z.cs<=.1)),('+ спред<=0.05',fz(z)&(z.cs<=.05)),('спред<=0.05 без зони',(z.cs<=.05)&~fz(z)),('структура D за + свіжа зона D + спред<=0.05',fz(z)&(z.tr1440>0)&(z.cs<=.05)),('структура D проти + свіжа зона D + спред<=0.05',fz(z)&(z.tr1440<0)&(z.cs<=.05)),('зона D вже тронута + спред<=0.05',((z.fvg1440>0)|(z.ob1440>0))&~fz(z)&(z.cs<=.05))]
    table(z,rows,'перший сигнал');h=Z['коли дно на H1+'];rows=[('свіжа зона D',fz(h)),('+ спред<=0.1',fz(h)&(h.cs<=.1)),('+ спред<=0.05',fz(h)&(h.cs<=.05)),('дно H1+, спред<=0.05 без зони',~fz(h)&(h.cs<=.05)),('структура D за + свіжа + спред<=0.1',fz(h)&(h.tr1440>0)&(h.cs<=.1))];table(h,rows,'дно на H1+')
    # проти випадкового входу поруч + по роках + гроші
    for n,x in(('A: перший сигнал, свіжа D, спред<=0.05',z[fz(z)&(z.cs<=.05)]),('B: дно H1+, свіжа D, спред<=0.1',h[fz(h)&(h.cs<=.1)])):
        U=x[['s','f','now','sd','e','sl','cs']].copy();panic.U=U
        with Pool(2) as p: v=pd.concat(p.map(panic.one,panic.SS,chunksize=1))
        v=v[v.p1.notna()&v.kh.notna()].sort_values('now');v['d']=v.now.dt.strftime('%y%m%d');print('\n',n)
        for pn,pf in PR+(('2026',lambda z:z.now>='2026'),('груд',lambda z:z.now>='2026-12-01')):
            w=v[pf(v)];r=w.p1-w.cs;r3=w.p3-w.cs;print(f'  {pn}: n={len(w)} 1R {w.h1.mean():.1%} випадк.поруч {w.kh.mean():.1%} t{tt(w.h1-w.kh,w.d):+.1f} | 1R PF {PF(r):.2f} ${cash(r):,.0f} дд{dd(r):.0%} | 2R PF {PF(w.p2-w.cs):.2f} | 3R PF {PF(r3):.2f} ${cash(r3):,.0f} дд{dd(r3):.0%} | 5R PF {PF(w.p5-w.cs):.2f}')
        r=v.p3-v.cs;print('  по роках 3R',r.groupby(v.now.dt.year).agg(['size','sum']).round(0).astype(int).T.values.tolist());print('  по роках 1R',(v.p1-v.cs).groupby(v.now.dt.year).sum().round(0).astype(int).tolist())
        g=(v.p3-v.cs).groupby(v.s).mean();print('  ринків у плюсі 3R',(g>0).sum(),'з',len(g),'бік',(v.p3-v.cs).groupby(v.sd).mean().round(3).to_dict())
    d=z[(z.now>='2026-12-01')];f=fz(d);print('грудень: днищ',len(d),'≥1R',int(d.y.sum()),'| свіжа D',f.sum(),int(d.y[f].sum()),'макс',round(d.pk[f].max(),1),'≥3R',int((d.pk[f]>=3).sum()));print('частка від дн. структури в грудні: H4 за',round(d.y[d.tr240>0].mean(),3),(d.tr240>0).sum(),'H4 проти',round(d.y[d.tr240<0].mean(),3),'D за',round(d.y[d.tr1440>0].mean(),3),'D проти',round(d.y[d.tr1440<0].mean(),3))
